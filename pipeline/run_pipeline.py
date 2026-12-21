"""
PPE compliance pipeline: video -> detector -> PPE-to-person association -> ByteTrack
-> per-track smoothing -> danger-zone timer -> one alert per worker per violation.

Example:
  python run_pipeline.py --weights best.pt --source site.mp4 --zones zones.json --out out_site

Outputs in --out:
  annotated.mp4   boxes, track IDs, PPE status, zone, timers, alerts
  alerts.csv      one row per alert (time, track, violation, zone, snapshot)
  workers.csv     per-worker compliance record
  snapshots/      full frame saved at each alert
  timing.txt      mean ms per stage (decode, detect+track, logic, draw/write)
"""
import argparse, csv, json, time
from collections import defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO, RTDETR

from ppe_logic import AssocConfig, MonitorConfig, ViolationMonitor, associate

GREEN, RED, AMBER, GREY, WHITE = (60, 180, 75), (40, 40, 220), (0, 170, 255), (160, 160, 160), (255, 255, 255)


def load_model(path):
    m = RTDETR(path) if "rtdetr" in Path(path).name.lower() else YOLO(path)
    return m


def load_zones(path, w, h):
    if not path:
        return {"whole_frame": [(0, 0), (w, 0), (w, h), (0, h)]}
    data = json.loads(Path(path).read_text())
    zones = {}
    for z in data["zones"]:
        pts = z["polygon"]
        norm = all(0 <= v <= 1 for p in pts for v in p)
        zones[z["name"]] = [(p[0] * w, p[1] * h) if norm else (p[0], p[1]) for p in pts]
    return zones


def draw(frame, persons, view, zones, ppe, alerts_now, show_ppe):
    for name, poly in zones.items():
        pts = [(int(x), int(y)) for x, y in poly]
        for i in range(len(pts)):
            cv2.line(frame, pts[i], pts[(i + 1) % len(pts)], AMBER, 2)
        cv2.putText(frame, name, pts[0], cv2.FONT_HERSHEY_SIMPLEX, 0.6, AMBER, 2)
    if show_ppe:
        for cls, b, conf in ppe:
            c = GREEN if cls in ("helmet", "vest") else RED
            cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), c, 1)
    for tid, b in persons.items():
        v = view.get(tid, {})
        bad = v.get("helmet") is False or v.get("vest") is False
        unknown = v.get("helmet") is None and v.get("vest") is None
        c = RED if bad else GREY if unknown else GREEN
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
        mark = lambda s: "?" if s is None else ("ok" if s else "NO")
        label = f"ID {tid} H:{mark(v.get('helmet'))} V:{mark(v.get('vest'))}"
        for k, sec in v.get("timers", {}).items():
            label += f" {k} {sec:.1f}s"
        cv2.putText(frame, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)
    for i, a in enumerate(alerts_now):
        txt = f"ALERT  ID {a['track_id']}  {a['violation']}  in {a['zone']}"
        cv2.putText(frame, txt, (20, 40 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, RED, 3)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="video file or camera index")
    ap.add_argument("--zones", help="zones.json; omitted = whole frame is the danger zone")
    ap.add_argument("--out", default="pipeline_out")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.1, help="detector threshold (low, so ByteTrack sees weak boxes)")
    ap.add_argument("--person-conf", type=float, default=0.25, help="min conf for a person to start a track")
    ap.add_argument("--ppe-conf", type=float, default=0.25, help="min conf for a PPE box to be used")
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--alert-after", type=float, default=3.0)
    ap.add_argument("--window", type=float, default=1.0, help="smoothing window, seconds")
    ap.add_argument("--fps", type=float, help="override video fps")
    ap.add_argument("--device", default=None, help="e.g. 0 or cpu")
    ap.add_argument("--show-ppe", action="store_true", help="also draw raw PPE boxes")
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out); (out / "snapshots").mkdir(parents=True, exist_ok=True)
    src = int(a.source) if a.source.isdigit() else a.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {a.source}")
    fps = a.fps or cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    zones = load_zones(a.zones, w, h)

    model = load_model(a.weights)
    names = model.names
    monitor = ViolationMonitor(zones, MonitorConfig(fps=fps, window_s=a.window, alert_after_s=a.alert_after))
    assoc_cfg = AssocConfig()
    writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    alerts_f = open(out / "alerts.csv", "w", newline="")
    alerts_csv = csv.DictWriter(alerts_f, ["time_s", "frame", "track_id", "violation", "zone",
                                           "duration_s", "box", "snapshot"])
    alerts_csv.writeheader()
    workers = defaultdict(lambda: {"first_s": None, "last_s": 0, "frames": 0, "no_helmet_frames": 0,
                                   "no_vest_frames": 0, "unknown_helmet_frames": 0,
                                   "unknown_vest_frames": 0, "in_zone_frames": 0, "alerts": 0})
    timing = defaultdict(float)
    n_alerts, fi = 0, 0

    while True:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok or (a.max_frames and fi >= a.max_frames):
            break
        t1 = time.perf_counter()
        r = model.track(frame, persist=True, tracker=a.tracker, conf=a.conf, imgsz=a.imgsz,
                        device=a.device, verbose=False)[0]
        t2 = time.perf_counter()

        persons, ppe = {}, []
        bx = r.boxes
        ids = bx.id.int().tolist() if bx.id is not None else [None] * len(bx)
        for box, c, conf, tid in zip(bx.xyxy.tolist(), bx.cls.int().tolist(), bx.conf.tolist(), ids):
            cls = names[c]
            if cls == "person":
                if tid is not None and conf >= a.person_conf:
                    persons[tid] = box
            elif conf >= a.ppe_conf:
                ppe.append((cls, box, conf))

        status = associate(persons, ppe, assoc_cfg)
        alerts, view = monitor.update(fi, persons, status)
        t3 = time.perf_counter()

        tsec = fi / fps
        for tid, v in view.items():
            wk = workers[tid]
            wk["first_s"] = tsec if wk["first_s"] is None else wk["first_s"]
            wk["last_s"] = tsec
            wk["frames"] += 1
            wk["no_helmet_frames"] += v["helmet"] is False
            wk["no_vest_frames"] += v["vest"] is False
            wk["unknown_helmet_frames"] += v["helmet"] is None
            wk["unknown_vest_frames"] += v["vest"] is None
            wk["in_zone_frames"] += v["zone"] is not None

        frame = draw(frame, persons, view, zones, ppe, alerts, a.show_ppe)
        for al in alerts:
            n_alerts += 1
            snap = out / "snapshots" / f"alert_{n_alerts:04d}_id{al['track_id']}_{al['violation']}.jpg"
            cv2.imwrite(str(snap), frame)
            alerts_csv.writerow({**al, "snapshot": snap.name})
            workers[al["track_id"]]["alerts"] += 1
            print(f"[{al['time_s']:7.2f}s] ALERT track {al['track_id']} {al['violation']} in {al['zone']}")
        writer.write(frame)
        t4 = time.perf_counter()

        for k, dt in zip(("decode", "detect+track", "logic", "draw+write"), (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
            timing[k] += dt
        fi += 1

    cap.release(); writer.release(); alerts_f.close()

    with open(out / "workers.csv", "w", newline="") as f:
        cols = ["track_id", "first_s", "last_s", "frames", "no_helmet_frames", "no_vest_frames",
                "unknown_helmet_frames", "unknown_vest_frames", "in_zone_frames", "alerts"]
        wr = csv.DictWriter(f, cols); wr.writeheader()
        for tid in sorted(workers):
            wk = workers[tid]
            wr.writerow({"track_id": tid, **{k: round(v, 2) if isinstance(v, float) else v for k, v in wk.items()}})

    total = sum(timing.values())
    lines = [f"frames: {fi}", f"end-to-end fps: {fi / total:.1f}" if total else "no frames"]
    lines += [f"{k}: {1000 * v / max(fi, 1):.1f} ms/frame" for k, v in timing.items()]
    lines += [f"alerts: {n_alerts}", f"tracks: {len(workers)}"]
    (out / "timing.txt").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"outputs in {out.resolve()}")


if __name__ == "__main__":
    main()
