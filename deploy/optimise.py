"""
D2 task 1: shrink the chosen detector and report accuracy lost against speed gained.

Exports the trained YOLO26-s weights to several CPU runtimes and precisions, evaluates each
on the held-out TEST split (INT8 is calibrated on the VAL split, so test stays unseen),
and times pure inference on this machine's CPU.

Variants (names used in the tables):
  pt_fp32_640     PyTorch, the D1 reference
  onnx_fp32_640   ONNX Runtime, FP32
  ov_fp32_640     OpenVINO, FP32
  ov_int8_640     OpenVINO, INT8 (NNCF post-training quantisation)
  ov_int8_480     OpenVINO, INT8, smaller input (second shrinking method, for comparison)

Example:
  python optimise.py --weights ..\\weights\\yolo26s_best.pt --data ..\\merged_ppe\\data.yaml --out models

Outputs in --out:
  <variant>/...                exported model files
  optimisation.csv             mAP, per-class recall, ms/img, fps, size, and the change vs pt_fp32_640
"""
import argparse, csv, json, platform, shutil, time
from pathlib import Path

import numpy as np

CLASSES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
VARIANTS = {
    "pt_fp32_640": dict(fmt=None, imgsz=640),
    "onnx_fp32_640": dict(fmt="onnx", imgsz=640),
    "ov_fp32_640": dict(fmt="openvino", imgsz=640),
    "ov_int8_640": dict(fmt="openvino", imgsz=640, int8=True),
    "ov_int8_480": dict(fmt="openvino", imgsz=480, int8=True),
}


def export(weights, name, spec, out, data, calib_fraction):
    from ultralytics import YOLO
    dst = out / name
    if spec["fmt"] is None:
        return Path(weights)
    if dst.exists():
        try:
            found = locate(dst, spec["fmt"])
            print(f"[skip export] {name} already in {dst}")
            return found
        except StopIteration:
            shutil.rmtree(dst)                 # leftover of a failed export
    dst.mkdir(parents=True, exist_ok=True)
    tmp = dst / "best.pt"                      # export next to a private copy, so names never clash
    shutil.copy(weights, tmp)
    kw = dict(format=spec["fmt"], imgsz=spec["imgsz"], batch=1, dynamic=False, device="cpu")
    if spec["fmt"] == "onnx":
        kw.update(simplify=True)
    if spec.get("int8"):
        kw.update(int8=True, data=str(data), fraction=calib_fraction)   # NNCF calibration on val images
    YOLO(str(tmp)).export(**kw)
    tmp.unlink()
    return locate(dst, spec["fmt"])


def locate(dst, fmt):
    if fmt == "onnx":
        return next(dst.glob("*.onnx"))
    return next(p for p in dst.iterdir() if p.is_dir() and p.name.endswith("openvino_model"))


def size_mb(p):
    p = Path(p)
    files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
    return sum(f.stat().st_size for f in files) / 1e6


def evaluate(model_path, imgsz, data, split):
    from ultralytics import YOLO
    m = YOLO(str(model_path), task="detect")
    r = m.val(data=str(data), split=split, imgsz=imgsz, batch=1, device="cpu",
              plots=False, verbose=False, project=str(Path(model_path).parent / "_val"), name="run", exist_ok=True)
    rec = {c: float("nan") for c in CLASSES}
    for i, ci in enumerate(r.box.ap_class_index):
        rec[CLASSES[int(ci)]] = float(r.box.r[i])
    return {"mAP50": r.box.map50, "mAP50_95": r.box.map, **{f"R_{c}": v for c, v in rec.items()}}


def speed(model_path, imgsz, images, warmup=10):
    """Pure model time per image (pre-process + inference + NMS), batch 1, CPU."""
    import cv2
    from ultralytics import YOLO
    m = YOLO(str(model_path), task="detect")
    frames = [cv2.imread(str(p)) for p in images]
    for f in frames[:warmup]:
        m.predict(f, imgsz=imgsz, device="cpu", verbose=False)
    t = []
    for f in frames:
        t0 = time.perf_counter()
        m.predict(f, imgsz=imgsz, device="cpu", verbose=False)
        t.append(time.perf_counter() - t0)
    t = np.array(t) * 1000
    return {"ms_mean": t.mean(), "ms_p95": np.percentile(t, 95), "fps": 1000 / t.mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="trained YOLO26-s best.pt")
    ap.add_argument("--data", required=True, help="merged_ppe/data.yaml (needs val and test splits)")
    ap.add_argument("--out", default="models")
    ap.add_argument("--split", default="test")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--calib-fraction", type=float, default=0.5, help="share of val images used for INT8 calibration")
    ap.add_argument("--speed-images", type=int, default=200)
    ap.add_argument("--speed-only", action="store_true",
                    help="keep the accuracy columns of an existing optimisation.csv, re-time speed only "
                         "(use on an idle machine, on mains power)")
    a = ap.parse_args()

    import yaml
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(a.data).read_text())
    root = Path(cfg.get("path") or Path(a.data).parent)
    imgs = sorted((root / cfg[a.split]).glob("*.*"))
    imgs = [p for p in imgs if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]
    rng = np.random.default_rng(42)
    speed_imgs = [imgs[i] for i in sorted(rng.choice(len(imgs), min(a.speed_images, len(imgs)), replace=False))]

    prev = {}
    if a.speed_only:
        with open(out / "optimisation.csv") as f:
            prev = {r["variant"]: r for r in csv.DictReader(f)}
    rows = []
    for name in a.variants:
        spec = VARIANTS[name]
        print(f"\n=== {name} ===")
        path = export(a.weights, name, spec, out, a.data, a.calib_fraction)
        cache = out / f"{name}_result.json"
        if cache.exists() and not a.speed_only:
            rows.append(json.loads(cache.read_text())); print("[cached]", rows[-1]); continue
        if a.speed_only:
            keys = ["mAP50", "mAP50_95"] + [f"R_{c}" for c in CLASSES]
            acc = {k: float(prev[name][k]) for k in keys}
        else:
            acc = evaluate(path, spec["imgsz"], a.data, a.split)
        spd = speed(path, spec["imgsz"], speed_imgs)
        row = {"variant": name, "imgsz": spec["imgsz"], "size_MB": size_mb(path), **acc, **spd, "path": str(path)}
        row = {k: (float(v) if isinstance(v, np.floating) else v) for k, v in row.items()}
        cache.write_text(json.dumps(row))
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})

    ref = next((r for r in rows if r["variant"] == "pt_fp32_640"), rows[0])
    for r in rows:
        r["d_mAP50_pts"] = 100 * (r["mAP50"] - ref["mAP50"])
        r["d_R_no_helmet_pts"] = 100 * (r["R_no_helmet"] - ref["R_no_helmet"])
        r["speedup_x"] = ref["ms_mean"] / r["ms_mean"]
        r["meets_5pt_rule"] = r["d_R_no_helmet_pts"] >= -5.0

    cols = ["variant", "imgsz", "size_MB", "mAP50", "mAP50_95"] + [f"R_{c}" for c in CLASSES] + \
           ["ms_mean", "ms_p95", "fps", "speedup_x", "d_mAP50_pts", "d_R_no_helmet_pts", "meets_5pt_rule", "path"]
    with open(out / "optimisation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in cols})
    hw = {"cpu": platform.processor(), "machine": platform.machine(), "python": platform.python_version(),
          "split": a.split, "speed_images": len(speed_imgs), "seed": 42}
    (out / "optimisation_hardware.json").write_text(json.dumps(hw, indent=2))
    print(f"\nwrote {out / 'optimisation.csv'}")


if __name__ == "__main__":
    main()
