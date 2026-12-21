# PPE compliance pipeline (Deliverable 1, tasks 3–5)

Video → detector → PPE-to-person association → ByteTrack → smoothing → danger-zone timer → one alert per worker per violation.

| File | What it does |
|---|---|
| `ppe_logic.py` | Association, zone test, per-track smoothing and alert timer (pure Python) |
| `run_pipeline.py` | Runs the full pipeline on a video and writes the annotated video, alerts and per-worker record |
| `eval_tracking.py` | MOTA, IDF1 and ID switches against a clip labelled in CVAT |
| `test_ppe_logic.py` | 10 tests for the logic: `python test_ppe_logic.py` |
| `zones_example.json` | Example danger zone |

## Install
```
pip install -r requirements.txt
```

## 1. Run the pipeline
```
python run_pipeline.py --weights runs/yolo26s/weights/best.pt --source site.mp4 --zones zones.json --out out_site
```
Outputs in `out_site/`:
- `annotated.mp4` – track IDs, helmet/vest status (`ok`, `NO`, `?` = not visible), zone, running timers, alert banner. Use it for the demo video.
- `alerts.csv` – one row per alert: time, frame, track ID, violation, zone, how long it lasted, snapshot file.
- `workers.csv` – the per-worker compliance record: when each track was seen, frames without helmet/vest, frames in the zone, number of alerts.
- `snapshots/` – the frame at each alert.
- `timing.txt` – ms per frame for decode, detect+track, logic, draw+write, and end-to-end fps.

Useful options:
| Option | Default | Meaning |
|---|---|---|
| `--zones` | whole frame | JSON polygons; values ≤ 1 are fractions of width/height, otherwise pixels |
| `--alert-after` | 3.0 | seconds a violation must last inside a zone |
| `--window` | 1.0 | smoothing window in seconds (majority vote, min 5 observations) |
| `--ppe-conf` | 0.25 | lower it to raise no_helmet recall (more false PPE boxes) |
| `--person-conf` | 0.25 | min confidence for a person to be tracked |
| `--conf` | 0.1 | detector threshold; low so ByteTrack can use weak boxes |
| `--device` | auto | `cpu` or `0` |
| `--show-ppe` | off | also draw the raw PPE boxes |

### Drawing a zone
Open one frame of the video in any image viewer that shows pixel coordinates (or Paint), note the corners of the danger area in order, and write them in `zones.json`. Fractions (0–1) work for any resolution.

## 2. Tracking metrics on one labelled clip
1. In CVAT, create a task from a 20–60 s clip (no frame step), add ONE label `person`, and draw every worker as a **track** (keyframes + interpolation).
2. Export → **MOT 1.1**, unzip.
3. Run:
```
python eval_tracking.py --weights runs/yolo26s/weights/best.pt --video clip.mp4 --gt export/gt/gt.txt --out track_eval
```
It prints and saves MOTA, MOTP, IDF1, ID switches, precision, recall, mostly tracked/lost (`track_eval/tracking_metrics.csv`).

## How the logic works
- **Association.** A helmet/no_helmet box belongs to the person whose head band (top 35% of the person box) contains at least 50% of it; a vest/no_vest box needs 50% inside the torso band (15–75%). With overlapping workers, every PPE box is scored against every person, and pairs are assigned one-to-one, highest share first, so one helmet never counts for two people.
- **Tracking.** Ultralytics ByteTrack; person boxes with a track ID become workers.
- **Smoothing.** Each worker's helmet and vest status is the majority over the last 1 s of observations (needs 5); a tie counts as wearing, to avoid false alarms. Frames where the head or torso isn't visible don't vote.
- **Violation.** A timer runs while the worker's foot point (bottom-centre of the box) is inside a zone and the smoothed status is "missing". After 3 s, one alert. The same worker can raise the same violation again only after 2 s compliant or out of the zone. Tracks unseen for 5 s are forgotten.

Not yet done: pose-keypoint association (bonus), face blurring of snapshots (Deliverable 2).
