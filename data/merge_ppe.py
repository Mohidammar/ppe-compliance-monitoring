"""
Merge several YOLO-format PPE datasets into one 5-class dataset:
    0 person, 1 helmet, 2 no_helmet, 3 vest, 4 no_vest

Usage:
    python merge_ppe.py --out merged_ppe \
        --src mendeley=path/to/mendeley \
        --src ultra=path/to/construction-ppe \
        --src rf=path/to/roboflow_export
    add --inspect to only print each dataset's classes and how they will map.

Classes are matched by NAME (read from each dataset's data.yaml / classes.txt),
so differing index orders are handled. Unknown class names stop the run unless
--drop-unknown is given, so nothing is silently mislabelled.
Splits found in the source (train / val|valid / test) are kept; images with no
split in their path are split 80/10/10 with a fixed seed.
"""
import argparse, random, re, shutil, sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

TARGET = ["person", "helmet", "no_helmet", "vest", "no_vest"]

def norm(name: str) -> str:
    return re.sub(r"[\s\-]+", "_", name.strip().lower())

# normalised source name -> target name, or None to drop
SYNONYMS = {
    # person
    "person": "person", "worker": "person", "human": "person", "people": "person",
    # helmet
    "helmet": "helmet", "hardhat": "helmet", "hard_hat": "helmet",
    "safety_helmet": "helmet", "with_helmet": "helmet",
    # no helmet
    "no_helmet": "no_helmet", "no_hardhat": "no_helmet", "nohelmet": "no_helmet",
    "no_hard_hat": "no_helmet", "without_helmet": "no_helmet",
    # vest
    "vest": "vest", "safety_vest": "vest", "reflective_vest": "vest",
    "high_vis_vest": "vest", "hi_vis_vest": "vest", "with_vest": "vest",
    # no vest
    "no_vest": "no_vest", "no_safety_vest": "no_vest", "novest": "no_vest",
    "no_reflective_vest": "no_vest", "without_vest": "no_vest",
    # known classes to drop
    **{k: None for k in [
        "gloves", "glove", "boots", "boot", "goggles", "goggle", "glasses",
        "no_gloves", "no_glove", "no_boots", "no_goggle", "no_goggles",
        "mask", "no_mask", "safety_cone", "cone", "forklift", "machinery",
        "vehicle", "excavator", "ladder", "truck", "dump_truck", "bus", "car",
        "sedan", "suv", "van", "mini_van", "semi", "trailer", "fire_hydrant",
        "utility_pole", "wheel_loader", "none",
    ]},
}

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {"train": "train", "val": "val", "valid": "val",
                 "validation": "val", "test": "test"}


def read_names(root: Path):
    for y in sorted(root.rglob("*.yaml")) + sorted(root.rglob("*.yml")):
        try:
            d = yaml.safe_load(y.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(d, dict) and "names" in d:
            n = d["names"]
            return (dict(n) if isinstance(n, dict) else dict(enumerate(n))), y
    for c in root.rglob("classes.txt"):
        lines = [l.strip() for l in c.read_text(encoding="utf-8").splitlines() if l.strip()]
        return dict(enumerate(lines)), c
    sys.exit(f"[{root}] no data.yaml / classes.txt found - cannot read class names")


def build_map(tag, names, drop_unknown, overrides):
    idx_map, unknown = {}, []
    for i, n in names.items():
        key = norm(n)
        if key in overrides:
            tgt = overrides[key]
        elif key in SYNONYMS:
            tgt = SYNONYMS[key]
        else:
            unknown.append(n)
            tgt = None
        idx_map[int(i)] = TARGET.index(tgt) if tgt else None
    if unknown and not drop_unknown:
        sys.exit(f"[{tag}] unknown class names: {unknown}\n"
                 "Add them with --map 'name=target' (target one of "
                 f"{TARGET} or 'drop'), or pass --drop-unknown.")
    return idx_map, unknown


def find_image(lbl: Path):
    # .../labels/<rest>/x.txt  ->  .../images/<rest>/x.<ext>
    parts = list(lbl.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "labels":
            parts[i] = "images"
            break
    else:
        return None
    base = Path(*parts)
    stem = base.name[:-len(base.suffix)] if base.suffix else base.name
    for ext in IMG_EXT:
        # build name by string concat: stems like "x_jpg.rf.abc" contain dots
        for cand in (base.parent / (stem + ext), base.parent / (stem + ext.upper())):
            if cand.exists():
                return cand
    return None


def split_of(path: Path):
    for p in path.parts:
        if p.lower() in SPLIT_ALIASES:
            return SPLIT_ALIASES[p.lower()]
    return None


def convert_line(parts, idx_map):
    cls = int(float(parts[0]))
    new = idx_map.get(cls)
    if new is None:
        return None
    coords = [float(v) for v in parts[1:]]
    if len(coords) == 4:
        x, y, w, h = coords
    elif len(coords) >= 6 and len(coords) % 2 == 0:   # polygon -> bbox
        xs, ys = coords[0::2], coords[1::2]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        x, y, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    else:
        return None
    if w <= 0 or h <= 0:
        return None
    return f"{new} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", action="append", required=True, help="tag=path")
    ap.add_argument("--out", default="merged_ppe")
    ap.add_argument("--map", action="append", default=[],
                    help="extra mapping 'source name=target|drop', e.g. 'head=no_helmet'")
    ap.add_argument("--drop-unknown", action="store_true")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-background", type=float, default=0.10,
                    help="max share of no-label images per split (default 0.10); "
                         "pass 1 to keep all")
    a = ap.parse_args()

    overrides = {}
    for m in a.map:
        k, v = m.split("=", 1)
        v = norm(v)
        if v != "drop" and v not in TARGET:
            sys.exit(f"bad --map target: {v}")
        overrides[norm(k)] = None if v == "drop" else v

    rng = random.Random(a.seed)
    out = Path(a.out)
    records = []                        # (tag, split, img_path, stem, new_lines)

    for spec in a.src:
        tag, root = spec.split("=", 1)
        root = Path(root)
        names, src_file = read_names(root)
        idx_map, unknown = build_map(tag, names, a.drop_unknown or a.inspect, overrides)
        print(f"\n[{tag}] classes from {src_file}:")
        for i, n in sorted(names.items()):
            t = idx_map[int(i)]
            print(f"   {i:>2} {n!r:<22} -> {TARGET[t] if t is not None else 'DROP'}"
                  + ("   (UNKNOWN)" if n in unknown else ""))
        if a.inspect:
            continue

        labels = [p for p in root.rglob("*.txt")
                  if "labels" in p.parts and p.name != "classes.txt"]
        missing = 0
        src_count = Counter()
        for lbl in sorted(labels):
            img = find_image(lbl)
            if img is None:
                missing += 1
                continue
            split = split_of(lbl.relative_to(root))
            if split is None:
                r = rng.random()
                split = "train" if r < 0.8 else "val" if r < 0.9 else "test"
            new_lines = []
            for line in lbl.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if parts:
                    c = convert_line(parts, idx_map)
                    if c:
                        new_lines.append(c)
            records.append((tag, split, img, f"{tag}_{lbl.stem}", new_lines))
            src_count[split] += 1
            if not new_lines:
                src_count["background"] += 1
        print(f"   images: {dict(src_count)}   label files without image: {missing}")

    if a.inspect:
        return

    # cap background (no-label) images to --max-background of each split
    if a.max_background is not None:
        f = a.max_background
        keep = []
        for split in ("train", "val", "test"):
            rs = [r for r in records if r[1] == split]
            fg = [r for r in rs if r[4]]
            bg = [r for r in rs if not r[4]]
            limit = int(f * len(fg) / (1 - f)) if f < 1 else len(bg)
            rng.shuffle(bg)
            if len(bg) > limit:
                print(f"[{split}] background images: {len(bg)} -> kept {limit} "
                      f"(max {f:.0%} of split)")
            keep += fg + bg[:limit]
        records = keep

    stats = defaultdict(Counter)        # split -> class counts
    imgs, bgs = Counter(), Counter()
    per_src = defaultdict(Counter)
    for tag, split, img, stem, new_lines in records:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, out / "images" / split / (stem + img.suffix.lower()))
        (out / "labels" / split / (stem + ".txt")).write_text("\n".join(new_lines))
        imgs[split] += 1
        per_src[tag][split] += 1
        if not new_lines:
            bgs[split] += 1
        for l in new_lines:
            stats[split][TARGET[int(l.split()[0])]] += 1

    splits = {"train": "images/train", "val": "images/val"}
    if imgs["test"]:
        splits["test"] = "images/test"
    yaml.safe_dump({"path": str(out.resolve()), **splits,
                    "nc": len(TARGET), "names": dict(enumerate(TARGET))},
                   open(out / "data.yaml", "w"), sort_keys=False)

    print("\n=== merged dataset ===")
    print("images per split:", dict(imgs))
    print("background (no-label) images per split:", dict(bgs))
    print("images per source:", {k: dict(v) for k, v in per_src.items()})
    print(f"{'class':<10}" + "".join(f"{s:>9}" for s in ("train", "val", "test")) + "    total")
    for c in TARGET:
        row = [stats[s][c] for s in ("train", "val", "test")]
        print(f"{c:<10}" + "".join(f"{v:>9}" for v in row) + f"{sum(row):>9}")
    print(f"\nwrote {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
