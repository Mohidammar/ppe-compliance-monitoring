"""
Deployed PPE compliance system (D2 task 2): one video stream -> optimised detector on CPU
(OpenVINO or ONNX Runtime) -> ByteTrack on persons -> PPE association -> violation logic
-> face-blurred alerts in a local SQLite store that the dashboard reads.

Stages, each timed separately:
  decode   read + decode the next frame (runs in its own thread, overlapped with the rest)
  detect   detector pre-process + inference + NMS
  track    ByteTrack update on person boxes
  logic    PPE association + smoothing + danger-zone timer
  output   alert storage, live view for the dashboard, optional window / annotated video

Example (live demo, dashboard reads ./store):
  python ppe_system.py --model models\\ov_int8_480\\best_int8_openvino_model --imgsz 480 ^
                       --source site.mp4 --zones zones.json --store store --show
Benchmark (no window, no video, fixed length):
  python ppe_system.py --model ... --source site_1080p.mp4 --bench-frames 600 --stats run_stats.json
"""
import argparse, json, os, queue, sys, threading, time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline"))           # reuse the D1 logic, unchanged
from ppe_logic import AssocConfig, MonitorConfig, ViolationMonitor, associate  # noqa: E402

from degrade import enhance_low_light, is_dark  # noqa: E402
from store import AlertStore, blur_heads        # noqa: E402

GREEN, RED, AMBER, GREY = (60, 180, 75), (40, 40, 220), (0, 170, 255), (160, 160, 160)
TRACKER_CFG = dict(tracker_type="bytetrack", track_high_thresh=0.25, track_low_thresh=0.1,
                   new_track_thresh=0.25, track_buffer=30, match_thresh=0.8, fuse_score=True)


# ------------------------------------------------------------------ input
class Reader(threading.Thread):
    """Decodes frames ahead of the detector so decode time overlaps inference."""

    def __init__(self, source, max_frames=0, loop=False, realtime=False):
        super().__init__(daemon=True)
        self.src = int(source) if str(source).isdigit() else source
        self.cap = cv2.VideoCapture(self.src)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open {source}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.is_camera = isinstance(self.src, int) or str(source).startswith(("rtsp", "http"))
        self.max_frames, self.loop, self.realtime = max_frames, loop, realtime
        self.q = queue.Queue(maxsize=4)
        self.decode_s, self.n = 0.0, 0
        self.dropped = 0

    def run(self):
        t_start = time.perf_counter()
        while True:
            if self.max_frames and self.n >= self.max_frames:
                break
            t0 = time.perf_counter()
            ok, frame = self.cap.read()
            if not ok and self.loop and not self.is_camera:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
            if not ok:
                break
            self.decode_s += time.perf_counter() - t0
            idx = self.n
            self.n += 1
            if self.realtime and not self.is_camera:
                # play a file at its true frame rate: wait for the frame's time, drop it if the system is behind
                due = t_start + idx / self.fps
                now = time.perf_counter()
                if now < due:
                    time.sleep(due - now)
                if self.q.full():
                    self.dropped += 1
                    continue
            self.q.put((idx, frame))
        self.q.put(None)


# --------------------------------------------------------------- tracking
def make_tracker(fps):
    from ultralytics.trackers.byte_tracker import BYTETracker
    cfg = dict(TRACKER_CFG, track_buffer=max(1, int(round(fps))))   # keep lost tracks for ~1 s at any fps
    return BYTETracker(SimpleNamespace(**cfg))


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


def draw(frame, persons, view, zones, alerts_now, hud):
    for name, poly in zones.items():
        pts = np.array([(int(x), int(y)) for x, y in poly], np.int32)
        cv2.polylines(frame, [pts], True, AMBER, 2)
        cv2.putText(frame, name, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, AMBER, 2)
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
        cv2.putText(frame, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)
    for i, a in enumerate(alerts_now):
        cv2.putText(frame, f"ALERT ID {a['track_id']} {a['violation']} in {a['zone']}", (20, 80 + 34 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, RED, 3)
    cv2.putText(frame, hud, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return frame


def write_atomic(path, data_or_img, is_img=False):
    tmp = path.with_suffix(".tmp" + path.suffix)
    if is_img:
        cv2.imwrite(str(tmp), data_or_img, [cv2.IMWRITE_JPEG_QUALITY, 75])
    else:
        tmp.write_text(data_or_img)
    # Windows refuses the swap while the dashboard has the file open: retry briefly, then skip this
    # live update rather than stop monitoring (the live view is cosmetic; alerts are stored separately)
    for _ in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.02)


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=".pt, .onnx, or an *_openvino_model folder")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--source", required=True, help="video file, camera index, or rtsp:// URL")
    ap.add_argument("--zones", help="zones.json (normalised or pixel polygons); omitted = whole frame")
    ap.add_argument("--store", default="store", help="folder for alerts.db, blurred snapshots and live view")
    ap.add_argument("--retention-days", type=int, default=30)
    ap.add_argument("--conf", type=float, default=0.1, help="detector threshold (low so ByteTrack sees weak boxes)")
    ap.add_argument("--ppe-conf", type=float, default=0.25)
    ap.add_argument("--alert-after", type=float, default=3.0)
    ap.add_argument("--window", type=float, default=1.0)
    ap.add_argument("--enhance", choices=["auto", "on", "off"], default="auto",
                    help="low-light enhancement: auto = only when the frame is dark")
    ap.add_argument("--dark-threshold", type=float, default=70)
    ap.add_argument("--show", action="store_true", help="show an OpenCV window")
    ap.add_argument("--save-video", help="write the annotated (head-blurred) video here")
    ap.add_argument("--realtime", action="store_true", help="play a file at its frame rate (drops frames if slow)")
    ap.add_argument("--loop", action="store_true", help="loop a video file (for a long live demo)")
    ap.add_argument("--bench-frames", type=int, default=0, help="stop after N frames")
    ap.add_argument("--warmup", type=int, default=10, help="frames excluded from timing")
    ap.add_argument("--no-store", action="store_true", help="benchmark mode: do not write alerts")
    ap.add_argument("--stats", help="write run statistics (json) here")
    ap.add_argument("--threads", type=int, default=0, help="limit CPU threads for the runtime (0 = default)")
    ap.add_argument("--cpus", help="pin this process to logical CPUs, e.g. 0-3 or 0,1 (used by scaling.py)")
    a = ap.parse_args()

    if a.cpus:
        ids = []
        for part in a.cpus.split(","):
            lo, _, hi = part.partition("-")
            ids += list(range(int(lo), int(hi or lo) + 1))
        psutil.Process().cpu_affinity(ids)          # works for OpenVINO, ONNX Runtime and PyTorch alike
    if a.threads:
        os.environ["OMP_NUM_THREADS"] = str(a.threads)
        import torch; torch.set_num_threads(a.threads)
    from ultralytics import YOLO

    proc = psutil.Process()
    proc.cpu_percent(None)
    rss_start = proc.memory_info().rss

    reader = Reader(a.source, a.bench_frames, a.loop, a.realtime)
    fps_src = reader.fps
    zones = load_zones(a.zones, reader.w, reader.h)
    model = YOLO(a.model, task="detect")
    names = model.names
    person_id = next(k for k, v in names.items() if v == "person")
    tracker = make_tracker(fps_src)
    monitor = ViolationMonitor(zones, MonitorConfig(fps=fps_src, window_s=a.window, alert_after_s=a.alert_after))
    assoc_cfg = AssocConfig()

    store = None if a.no_store else AlertStore(a.store, a.retention_days)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    if store:
        store.start_run(run_id, a.source, a.model)
        live_img, live_stats = Path(a.store) / "live.jpg", Path(a.store) / "live_stats.json"
    writer = None
    if a.save_video:
        writer = cv2.VideoWriter(a.save_video, cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (reader.w, reader.h))

    # warm the model before the clock starts
    dummy = np.zeros((reader.h or 1080, reader.w or 1920, 3), np.uint8)
    for _ in range(3):
        model.predict(dummy, imgsz=a.imgsz, conf=a.conf, device="cpu", verbose=False)

    reader.start()
    t_stage = defaultdict(float)
    n_timed, n_alerts, n_frames, n_enhanced = 0, 0, 0, 0
    peak_rss, cpu_samples = proc.memory_info().rss, []
    t_wall0, t_live = None, 0.0
    decode_at_warm = 0.0

    while True:
        item = reader.q.get()
        if item is None:
            break
        fi, frame = item
        if n_frames == a.warmup:
            t_wall0 = time.perf_counter()
            decode_at_warm = reader.decode_s
            t_stage.clear(); n_timed = 0
            proc.cpu_percent(None)

        t0 = time.perf_counter()
        x = frame
        if a.enhance == "on" or (a.enhance == "auto" and is_dark(frame, a.dark_threshold)):
            x = enhance_low_light(frame); n_enhanced += 1
        r = model.predict(x, imgsz=a.imgsz, conf=a.conf, device="cpu", verbose=False)[0]
        t1 = time.perf_counter()

        boxes = r.boxes.cpu().numpy()
        cls = boxes.cls.astype(int)
        pmask = cls == person_id
        persons = {}
        tracks = tracker.update(boxes[pmask], frame)   # called on empty frames too, so lost tracks age out
        for t in tracks:
            persons[int(t[4])] = [float(v) for v in t[:4]]
        # privacy: blur EVERY person box the detector sees (even weak, untracked ones), not only tracked workers
        blur_boxes = [list(map(float, bx)) for bx in boxes.xyxy[pmask]] + list(persons.values())
        t2 = time.perf_counter()

        ppe = [(names[c], b.tolist(), float(s)) for c, b, s in zip(cls[~pmask], boxes.xyxy[~pmask], boxes.conf[~pmask])
               if s >= a.ppe_conf]
        status = associate(persons, ppe, assoc_cfg)
        alerts, view = monitor.update(fi, persons, status)
        t3 = time.perf_counter()

        if store:
            for al in alerts:
                n_alerts += 1
                store.add(run_id, a.source, al, frame, blur_boxes,
                          annotate=lambda im: draw(im, persons, view, zones, [al], f"track {al['track_id']}"))
                print(f"[{al['time_s']:7.2f}s] ALERT track {al['track_id']} {al['violation']} in {al['zone']}", flush=True)
        need_vis = a.show or writer is not None or (store and time.perf_counter() - t_live > 0.5)
        if need_vis:
            elapsed = (time.perf_counter() - t_wall0) if t_wall0 else 0
            hud = f"{n_timed / elapsed:.1f} fps" if elapsed > 0 else "warming up"
            vis = draw(blur_heads(frame, blur_boxes), persons, view, zones, alerts, hud)
            if store and time.perf_counter() - t_live > 0.5:
                write_atomic(live_img, cv2.resize(vis, (960, int(960 * vis.shape[0] / vis.shape[1]))), True)
                write_atomic(live_stats, json.dumps({"run_id": run_id, "fps": round(n_timed / elapsed, 2) if elapsed else 0,
                                                     "frame": fi, "tracks": len(persons), "alerts": n_alerts,
                                                     "stage_ms": {k: round(1000 * v / max(n_timed, 1), 2) for k, v in t_stage.items()},
                                                     "rss_mb": round(proc.memory_info().rss / 1e6, 1),
                                                     "updated": datetime.now().isoformat(timespec="seconds")}))
                t_live = time.perf_counter()
            if writer is not None:
                writer.write(vis)
            if a.show:
                cv2.imshow("PPE monitor", cv2.resize(vis, (1280, int(1280 * vis.shape[0] / vis.shape[1]))))
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
        t4 = time.perf_counter()

        if t_wall0 is not None:
            for k, dt in zip(("detect", "track", "logic", "output"), (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
                t_stage[k] += dt
            n_timed += 1
            if n_timed % 10 == 0:
                rss = proc.memory_info().rss
                peak_rss = max(peak_rss, rss)
                cpu_samples.append(proc.cpu_percent(None))
            if store and n_timed % 100 == 0:
                store.update_run(run_id, (fi + 1) / fps_src, fi + 1, n_timed / (time.perf_counter() - t_wall0), n_alerts)
        n_frames += 1

    wall = (time.perf_counter() - t_wall0) if t_wall0 else 0.0
    mi = proc.memory_info()
    peak_rss = max(peak_rss, getattr(mi, "peak_wset", 0), mi.rss)
    ncpu = psutil.cpu_count(logical=True)
    stats = {
        "run_id": run_id, "source": str(a.source), "model": a.model, "imgsz": a.imgsz,
        "resolution": f"{reader.w}x{reader.h}", "source_fps": fps_src,
        "frames_timed": n_timed, "frames_total": n_frames, "frames_dropped": reader.dropped,
        "fps_end_to_end": round(n_timed / wall, 2) if wall else 0,
        "stage_ms": {"decode": round(1000 * (reader.decode_s - decode_at_warm) / max(n_timed, 1), 2),
                     **{k: round(1000 * v / max(n_timed, 1), 2) for k, v in t_stage.items()}},
        "peak_mem_MB": round(peak_rss / 1e6, 1), "mem_start_MB": round(rss_start / 1e6, 1),
        "cpu_percent_of_machine": round(float(np.mean(cpu_samples)) / ncpu, 1) if cpu_samples else None,
        "cpu_logical_cores": ncpu, "low_light_enhanced_frames": n_enhanced, "alerts": n_alerts,
        "footage_s": round(n_frames / fps_src, 2),
    }
    if store:
        store.update_run(run_id, n_frames / fps_src, n_frames, stats["fps_end_to_end"], n_alerts)
        store.close()
    if writer is not None:
        writer.release()
    if a.show:
        cv2.destroyAllWindows()
    print(json.dumps(stats, indent=2))
    if a.stats:
        Path(a.stats).write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
