"""
D2 task 3: stress-test set (low light, motion blur, noise) made in code from the TEST split,
recall per class per condition, then the weakest condition improved by a test-time fix.

Example:
  python robustness.py --model models\\ov_int8_480\\best_int8_openvino_model --imgsz 480 ^
                       --data ..\\merged_ppe\\data.yaml --out stress

Steps
  1. build   stress/<condition>/images + labels (labels copied unchanged: the effects do not move objects)
             stress/<condition>_fixed/... the same degraded images after the matching fix
  2. eval    clean, each condition, and each fixed condition, with the same model and settings
  3. report  robustness.csv (recall per class, mAP) and the weakest condition by no_helmet + person recall

Use --fix-all to evaluate the fix on every condition (default: only the weakest, as the brief asks).
"""
import argparse, csv, shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from degrade import CONDITIONS, DEGRADE, FIX

CLASSES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def build(src_imgs, src_lbls, out, cond, seed, fix=False):
    d = out / (cond + ("_fixed" if fix else ""))
    if (d / "images").exists() and len(list((d / "images").iterdir())) == len(src_imgs):
        return d
    (d / "images").mkdir(parents=True, exist_ok=True)
    (d / "labels").mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(src_imgs):
        rng = np.random.default_rng(seed + i)          # same degradation for plain and fixed copies
        img = DEGRADE[cond](cv2.imread(str(p)), rng)
        if fix:
            img = FIX[cond](img)
        cv2.imwrite(str(d / "images" / (p.stem + ".jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lb = src_lbls / (p.stem + ".txt")
        if lb.exists():
            shutil.copy(lb, d / "labels" / lb.name)
    return d


def build_clean(src_imgs, src_lbls, out):
    d = out / "clean"
    (d / "images").mkdir(parents=True, exist_ok=True); (d / "labels").mkdir(parents=True, exist_ok=True)
    for p in src_imgs:
        shutil.copy(p, d / "images" / p.name)
        lb = src_lbls / (p.stem + ".txt")
        if lb.exists():
            shutil.copy(lb, d / "labels" / lb.name)
    return d


def write_yaml(d):
    y = d / "data.yaml"
    y.write_text(yaml.safe_dump({"path": str(d.resolve()), "train": "images", "val": "images", "test": "images",
                                 "nc": len(CLASSES), "names": {i: c for i, c in enumerate(CLASSES)}}))
    return y


def evaluate(model, imgsz, data_yaml, split, tag, out):
    from ultralytics import YOLO
    m = YOLO(str(model), task="detect")
    r = m.val(data=str(data_yaml), split=split, imgsz=imgsz, batch=1, device="cpu", plots=False,
              verbose=False, project=str(out / "_val"), name=tag, exist_ok=True)
    rec = {c: float("nan") for c in CLASSES}
    for i, ci in enumerate(r.box.ap_class_index):
        rec[CLASSES[int(ci)]] = float(r.box.r[i])
    return {"condition": tag, "mAP50": r.box.map50, "mAP50_95": r.box.map, **{f"R_{c}": v for c, v in rec.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the deployed model (.pt, .onnx or *_openvino_model dir)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="stress")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fix-all", action="store_true")
    ap.add_argument("--max-images", type=int, default=0, help="random subset of the split (seeded); 0 = all")
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(a.data).read_text())
    root = Path(cfg.get("path") or Path(a.data).parent)
    img_dir = root / cfg[a.split]
    lbl_dir = Path(str(img_dir).replace("images", "labels"))
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    if a.max_images and a.max_images < len(imgs):
        rng = np.random.default_rng(a.seed)
        imgs = [imgs[i] for i in sorted(rng.choice(len(imgs), a.max_images, replace=False))]
    print(f"{len(imgs)} {a.split} images")

    # the clean baseline uses the same subset, so every row is comparable
    rows = [evaluate(a.model, a.imgsz, write_yaml(build_clean(imgs, lbl_dir, out)), "test", "clean", out)]
    for cond in CONDITIONS:
        d = build(imgs, lbl_dir, out, cond, a.seed)
        rows.append(evaluate(a.model, a.imgsz, write_yaml(d), "test", cond, out))
        print(rows[-1])

    # weakest = lowest mean of person and no_helmet recall (the two recalls the brief sets targets on)
    score = lambda r: np.nanmean([r["R_person"], r["R_no_helmet"]])
    deg = [r for r in rows if r["condition"] in CONDITIONS]
    weakest = min(deg, key=score)["condition"]
    print(f"weakest condition: {weakest}")
    for cond in (CONDITIONS if a.fix_all else (weakest,)):
        d = build(imgs, lbl_dir, out, cond, a.seed, fix=True)
        rows.append(evaluate(a.model, a.imgsz, write_yaml(d), "test", cond + "+fix", out))
        print(rows[-1])

    clean = rows[0]
    cols = ["condition", "mAP50", "mAP50_95"] + [f"R_{c}" for c in CLASSES] + ["d_R_person_pts", "d_R_no_helmet_pts"]
    with open(out / "robustness.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader()
        for r in rows:
            r["d_R_person_pts"] = 100 * (r["R_person"] - clean["R_person"])
            r["d_R_no_helmet_pts"] = 100 * (r["R_no_helmet"] - clean["R_no_helmet"])
            w.writerow({k: round(r[k], 4) if isinstance(r[k], float) else r[k] for k in cols})
    (out / "weakest.txt").write_text(weakest)
    print(f"wrote {out / 'robustness.csv'}")

    # a 3x2 contact sheet of one image (clean / degraded / fixed) for the report
    p = imgs[len(imgs) // 2]
    tiles = []
    for cond in CONDITIONS:
        rng = np.random.default_rng(a.seed + imgs.index(p))
        deg_img = DEGRADE[cond](cv2.imread(str(p)), rng)
        tiles.append(np.hstack([cv2.resize(deg_img, (320, 320)), cv2.resize(FIX[cond](deg_img), (320, 320))]))
    cv2.imwrite(str(out / "examples_degraded_vs_fixed.jpg"), np.vstack(tiles))


if __name__ == "__main__":
    main()
