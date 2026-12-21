"""
Tracking metrics (MOTA, IDF1, ID switches) for the person tracks on one labelled clip.

Ground truth: label the clip in CVAT with ONE label "person" drawn as tracks, then
Export -> "MOT 1.1". Unzip it; it contains gt/gt.txt (and gt/labels.txt).
Create the CVAT task from the SAME video file, with no frame step, so frame numbers match.

Example:
  python eval_tracking.py --weights best.pt --video clip.mp4 --gt cvat_export/gt/gt.txt --out track_eval
"""
import argparse, csv
from collections import defaultdict
from pathlib import Path

import numpy as np
if not hasattr(np, "asfarray"):          # motmetrics still calls np.asfarray, removed in NumPy 2
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)
import motmetrics as mm
import cv2
from ultralytics import YOLO, RTDETR


def load_gt(path, person_label="person"):
    """MOT 1.1 rows: frame, id, x, y, w, h, not_ignored, class_id, visibility (frame is 1-based)."""
    path = Path(path)
    keep_class = None
    labels = path.with_name("labels.txt")
    if labels.exists():
        names = [l.strip() for l in labels.read_text().splitlines() if l.strip()]
        if person_label in names:
            keep_class = names.index(person_label) + 1
    gt = defaultdict(list)
    for row in csv.reader(open(path)):
        if not row:
            continue
        f, tid, x, y, w, h = int(float(row[0])), int(float(row[1])), *map(float, row[2:6])
        if len(row) > 6 and int(float(row[6])) == 0:
            continue                                   # ignored box
        if keep_class is not None and len(row) > 7 and int(float(row[7])) != keep_class:
            continue
        gt[f].append((tid, [x, y, w, h]))
    return gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--gt", required=True, help="CVAT MOT 1.1 gt.txt")
    ap.add_argument("--out", default="track_eval")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--person-conf", type=float, default=0.25)
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--iou", type=float, default=0.5, help="min IoU for a match")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    gt = load_gt(a.gt)
    model = RTDETR(a.weights) if "rtdetr" in Path(a.weights).name.lower() else YOLO(a.weights)
    person_ids = [k for k, v in model.names.items() if v == "person"]

    cap = cv2.VideoCapture(a.video)
    acc = mm.MOTAccumulator(auto_id=True)
    pred_rows, f = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        f += 1                                            # MOT frames are 1-based
        r = model.track(frame, persist=True, tracker=a.tracker, conf=a.conf, imgsz=a.imgsz,
                        classes=person_ids, device=a.device, verbose=False)[0]
        pr_ids, pr_boxes = [], []
        if r.boxes.id is not None:
            for (x1, y1, x2, y2), tid, conf in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(),
                                                   r.boxes.conf.tolist()):
                if conf < a.person_conf:
                    continue
                pr_ids.append(tid); pr_boxes.append([x1, y1, x2 - x1, y2 - y1])
                pred_rows.append([f, tid, round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1),
                                  round(conf, 3), -1, -1, -1])
        g_ids = [t for t, _ in gt.get(f, [])]
        g_boxes = [b for _, b in gt.get(f, [])]
        dist = mm.distances.iou_matrix(g_boxes, pr_boxes, max_iou=1 - a.iou)
        acc.update(g_ids, pr_ids, dist)
    cap.release()

    with open(out / "pred_mot.txt", "w", newline="") as fh:
        csv.writer(fh).writerows(pred_rows)

    gt_frames = max(gt) if gt else 0
    if gt_frames != f:
        print(f"WARNING: video has {f} frames but ground truth goes to frame {gt_frames} - check frame step")

    mh = mm.metrics.create()
    summary = mh.compute(acc, name="person", metrics=[
        "num_frames", "mota", "motp", "idf1", "idp", "idr", "num_switches",
        "precision", "recall", "mostly_tracked", "mostly_lost", "num_false_positives", "num_misses"])
    summary.to_csv(out / "tracking_metrics.csv")
    print(mm.io.render_summary(summary, formatters=mh.formatters,
                               namemap=mm.io.motchallenge_metric_names))
    print(f"\nsaved {out / 'tracking_metrics.csv'} and {out / 'pred_mot.txt'}")


if __name__ == "__main__":
    main()
