# Real-Time Vision-Based PPE Compliance Monitoring

Finds construction workers without a **helmet** or **high-visibility vest** in live video, follows each worker with a tracker, and raises a face-blurred alert when a violation lasts 3 seconds inside a danger zone. It runs in real time on an ordinary laptop CPU, with no GPU.

<p align="center">
  <img src="docs/assets/dashboard_live.gif" width="720" alt="The dashboard playing the rooftop clip live: track IDs, danger zones, blurred heads, and the alert count rising">
  <br><sub>The dashboard during a live run: each worker's box and track ID, the two danger zones, blurred heads, and alerts counting up. Recorded on battery power while screen-capturing, so the FPS shown is below the benchmark figure.</sub>
</p>

> **Computer Vision CCP (AIC-304)**, BS Artificial Intelligence, 7th semester, Bahria University<br>
> **Team:** Habiba Fatima, Mohid Ammar · December 2026

## Highlights

- **Three datasets merged into one** (4,644 images) so the detector learns from varied sites, cameras and lighting instead of one dataset's look. [Details below.](#three-datasets-merged-to-generalise-better)
- **YOLO26-s, optimised for CPU:** an OpenVINO INT8 model at 480 px runs **7.6× faster** than the PyTorch model (13.45 vs 1.77 fps for the detector alone). It is 10.4 MB, and no_helmet recall did not drop.
- **13.9 fps end to end on a 1080p stream**, on an Intel i7-1165G7 laptop with no GPU. That covers decoding, detection, tracking, the violation logic and alert storage.
- **One alert per worker per violation:** ByteTrack keeps a track ID per worker, a 1-second majority vote smooths the PPE status, and an alert fires only after 3 seconds inside a danger zone.
- **Privacy by design:**
  - Heads are blurred before anything is written to disk.
  - Raw video is never stored.
  - Alerts are deleted after 30 days.
  - The dashboard is reachable only from the local machine.
- **Safety-officer dashboard:**
  - Live view.
  - Every alert with a blurred snapshot, time, zone and track ID.
  - Confirm / False alarm review, which gives the false-alarm rate per hour.
  - A video picker to switch feeds.

## Three datasets merged to generalise better

A detector trained on a single dataset learns that dataset's habits: its camera angles, its sites, its lighting, and how its annotators drew boxes. It then struggles on footage that looks different, which is exactly what happens when a model moves to a new site. To reduce this, we **merged three independent sources into one 5-class dataset**. The model sees scenes from different sources, cameras, sites and annotators during training.

| Source | Images | What it adds |
|---|---:|---|
| [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) | 993 | A second, independent collection, with 813 *missing helmet* boxes |
| [Roboflow Construction Hazard Detection](https://universe.roboflow.com/vdc-6wnua/construction-hazard-detection-chopr) | 3,567 | Most of the data (77% of images), with 3,177 *missing helmet* boxes |
| Our own frames, labelled in Roboflow | 84 | Local-style footage that neither public set covers |
| **Merged (`merged_ppe`)** | **4,644** | 3,544 train · 757 val · 343 test |

- **Same five classes everywhere:** `person, helmet, no_helmet, vest, no_vest`. [`data/merge_ppe.py`](data/merge_ppe.py) maps every source's class names to these by name (`hardhat`, `NO-Hardhat`, `safety_vest`, `worker`, ...).
- **Nothing silently mislabelled:** it drops classes outside the task (gloves, boots, vehicles, cones) and stops on any class name it does not recognise.
- **Box counts after merging:**

  | Class | Boxes |
  |---|---:|
  | person | 8,524 |
  | vest | 5,227 |
  | helmet | 4,232 |
  | no_vest | 4,070 |
  | no_helmet | 3,459 |

**How far this got us:** we did not train a single-dataset baseline, so the benefit of merging is the reason behind the design, not a number we measured.

The hardest test is our own local frames. On those, no_helmet recall is only 0.17, against 0.44 on the full test set. Local-looking data is clearly what the model needs more of, which is why we labelled our own frames and why collecting more of them is the first item in [Limitations](#limitations-and-next-steps).

The datasets are not redistributed here; see [`data/README.md`](data/README.md).

## How it works

```mermaid
flowchart LR
    A[Camera / video<br>1080p] --> B[Detector<br>YOLO26-s · OpenVINO INT8 · 480 px]
    B -->|person boxes| C[ByteTrack<br>track ID per worker]
    B -->|helmet / vest boxes| D[Association<br>helmet ↔ head · vest ↔ torso]
    C --> D
    D --> E[Smoothing<br>1 s majority vote]
    E --> F{In a danger zone<br>for 3 s?}
    F -->|yes| G[Alert<br>blur heads → SQLite + snapshot]
    G --> H[Dashboard<br>review · false-alarm rate]
```

- **Stage timings:** decoding runs in its own thread, so it overlaps inference. Every stage is timed separately: decode, detect, track, logic, output.
- **Dark frames:** when a frame is dark, an adaptive gamma + CLAHE step brightens it before detection.

## Results

### Detector: two models compared (test split, 343 images)

| Model | mAP50 | mAP50-95 | Recall no_helmet | Recall no_vest | GPU speed (T4) | Params | Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| **YOLO26-s** (deployed) | 0.719 | 0.434 | 0.444 | 0.540 | **44.0 fps** | **10.0 M** | **20.3 MB** |
| RT-DETR-L | 0.732 | 0.444 | 0.481 | 0.603 | 21.5 fps | 32.8 M | 66.2 MB |

RT-DETR-L is 1.3 points more accurate but twice as slow and over three times bigger, so YOLO26-s was deployed on the CPU.

### Optimisation for CPU (detector only, test split, i7-1165G7)

| Variant | Size | mAP50 | Recall no_helmet | Latency | FPS | Speed-up |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch FP32, 640 px | 20.3 MB | 0.719 | 0.444 | 565 ms | 1.77 | 1.0× |
| ONNX Runtime FP32, 640 px | 38.2 MB | 0.720 | 0.477 | 636 ms | 1.57 | 0.9× |
| OpenVINO FP32, 640 px | 38.3 MB | 0.720 | 0.477 | 314 ms | 3.19 | 1.8× |
| OpenVINO INT8, 640 px | 10.5 MB | 0.708 | 0.451 | 194 ms | 5.15 | 2.9× |
| **OpenVINO INT8, 480 px (deployed)** | **10.4 MB** | **0.689** | **0.447** | **74 ms** | **13.45** | **7.6×** |

- **Method:** INT8 is post-training quantisation with NNCF, calibrated on the validation split.
- **Cost:** 3.0 points of mAP50.
- **no_helmet recall:** unchanged (+0.3 points), well inside the 5-point limit.

<p align="center"><img src="deploy/results/fig_speed_accuracy.jpg" width="520" alt="Speed against accuracy for each model variant"></p>

### End to end on the laptop CPU

| Clip | Resolution | FPS end to end | Peak memory | Alerts |
|---|---|---:|---:|---:|
| Compliant workers indoors (benchmark) | 1920×1080 | **13.9** | 519 MB | 0 |
| Two compliant workers | 1080×1920 | 9.45* | 545 MB | 0 |
| Rooftop, workers without PPE | 1080×1920 | 7.92* | 608 MB | 9 |
| Night crowd (low-light on) | 1920×1080 | 7.65* | 569 MB | 0 |

\* These runs also wrote the annotated video to disk, which costs 20–40 ms per frame.

On the benchmark clip, each frame took about:

| Stage | Time per frame |
|---|---:|
| Detect | 63 ms |
| Decode (runs in parallel) | 10 ms |
| Output | 7.5 ms |
| Track | 1.1 ms |
| Logic | 0.2 ms |

The system used 32% of the CPU.

**Acceptance criteria:**

| Criterion | Target | Result |
|---|---|---|
| Speed on one 1080p stream, laptop CPU | ≥ 10 fps | **13.9 fps** ✔ |
| Drop in no_helmet recall after optimisation | ≤ 5 points | **+0.3 points** ✔ |
| Model size with tracker and dashboard | < 4 GB | **10.4 MB** model ✔ |
| False alarms | < 2 per hour | 0 on 37 s of compliant footage. An hour of footage is needed to confirm. |

### Robustness (150 test images, degradations made in code)

| Condition | mAP50 | Recall person | Recall no_helmet |
|---|---:|---:|---:|
| Clean | 0.633 | 0.590 | 0.416 |
| Low light (gamma 1.6, ×0.25, noise) | 0.500 | 0.473 | 0.294 |
| Motion blur (15 px) | 0.431 | 0.409 | 0.316 |
| Gaussian noise σ 25 (**weakest**) | 0.395 | 0.374 | 0.272 |
| Noise + non-local-means denoising | **0.466** | **0.421** | **0.294** |

Denoising recovers 7 of the 24 mAP50 points lost to noise.

<p align="center"><img src="deploy/results/stress/examples_degraded_vs_fixed.jpg" width="640" alt="Examples of degraded and repaired test images"></p>

### Scaling: several cameras on one laptop

| Streams | FPS per stream | Total FPS | Memory | CPU |
|---:|---:|---:|---:|---:|
| 1 | 11.9 | 11.9 | 0.5 GB | 76% |
| 2 | 11.5 | 22.9 | 1.0 GB | 81% |
| 4 | 7.6 | 30.2 | 2.0 GB | 84% |

One laptop handles about **3 cameras at 10 fps**.

## Snapshots

**Annotated video:** each worker gets a track ID and a helmet/vest status (H/V: ok, NO, ? = not visible). Danger zones are shown in orange. Every detected person's head is blurred.

The four clips, left to right: the rooftop (alerts), two compliant workers, workers indoors, and the night crowd. A timer starts as soon as a status looks wrong, for example `no_helmet 2.2s` on the right-hand worker indoors, but an alert fires only after 3 seconds, which filters out most flickering detections.

<p align="center"><img src="docs/assets/frames_annotated.jpg" width="900" alt="Annotated frames from the four test clips"></p>

**Alerts as they are stored:** the full frame (heads blurred) with the alert banner. The dashboard also keeps a crop of the worker.

<p align="center"><img src="docs/assets/alert_examples.jpg" width="720" alt="Two stored alert snapshots with blurred heads"></p>

**Alert review in the dashboard:** each alert shows its crop, violation, track ID, zone, time and how long it lasted, with **Confirm** and **False alarm** buttons. Reviewed false alarms give the false-alarm rate per hour.

<p align="center"><img src="docs/assets/dashboard_alerts.png" width="720" alt="The dashboard's list of alerts"></p>

## Quick start (Windows, CPU only)

```powershell
git clone <this repository>
cd ppe-compliance-monitoring
python -m venv venv
venv\Scripts\pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
venv\Scripts\pip install -r deploy\requirements.txt
venv\Scripts\python footage\get_clips.py          # 4 free Pexels test clips + 1080p copies
```

**Live demo:**
1. Double-click `deploy\START_LIVE_DEMO.bat`, or run:
   ```powershell
   venv\Scripts\python -m streamlit run deploy\dashboard.py --server.address 127.0.0.1 -- --store deploy\store_live
   ```
2. Open http://127.0.0.1:8501.
3. Pick a clip under **Video source** and press **Start**.

**Run on a real camera** (`--source 0` for a USB camera):

```powershell
venv\Scripts\python deploy\ppe_system.py --model deploy\models\ov_int8_480\best_int8_openvino_model --imgsz 480 `
    --source "rtsp://user:pass@CAMERA-IP/stream" --zones footage\zones_41633803.json --store deploy\store_live
```

- Draw danger zones for a new camera with `deploy\draw_zones.py`.
- The full technician guide, covering install, camera, zones, dashboard password and retention, is in [`deploy/SETUP.md`](deploy/SETUP.md).

**Reproduce the measurements:**
- `deploy/optimise.py`: model variants
- `deploy/robustness.py`: stress tests
- `deploy/scaling.py`: 1/2/4 streams
- `bash deploy/run_all.sh`: everything in order

The accuracy measurements need the merged dataset; see [`data/README.md`](data/README.md).

**Retrain:** open `training/train_ppe_colab.ipynb` (Google Colab, T4) or `training/train_ppe_kaggle.ipynb`.

## Repository layout

```
data/            merge_ppe.py: builds the 5-class merged dataset from the three sources
training/        Colab and Kaggle notebooks (YOLO26-s and RT-DETR-L)
weights/         yolo26s_best.pt: trained PyTorch weights (20 MB)
pipeline/        Deliverable 1: PPE-to-person association, smoothing, zone timer, tests
deploy/          Deliverable 2: the deployed system
  ppe_system.py    video → detect → track → logic → blurred alerts (per-stage timing)
  dashboard.py     Streamlit dashboard
  store.py         SQLite alert store, head blur, retention
  optimise.py      export + accuracy/speed of every variant
  robustness.py    low light, motion blur, noise + fixes
  scaling.py       1/2/4 parallel streams
  models/          ov_int8_480: the deployed OpenVINO INT8 model (10 MB) + optimisation.csv
  results/         measured results (JSON/CSV) and figures
  SETUP.md         technician setup guide
  ETHICS.md        one-page privacy and ethics note
footage/         zones per clip, get_clips.py to download the test clips
docs/            final IEEE report (D1 + D2), D1 technical note, README images
```

## Privacy and ethics

- **Heads are blurred** in every stored image and in the live view. Blurring happens before saving, for every detected person, tracked or not.
- **No raw video is stored.** Only alert snapshots and crops are kept, and they are deleted after 30 days.
- **Local only:** the dashboard listens on 127.0.0.1 only, can require a password (`PPE_DASH_PASSWORD`), and its CSV export contains no images.
- **Safety, not discipline:** alerts are for safety coaching, not disciplinary action. A person reviews every alert, and false alarms are tracked.

See [`deploy/ETHICS.md`](deploy/ETHICS.md).

## Limitations and next steps

- **Recall on violations is still modest:** no_helmet 0.45 and no_vest 0.54. Local-looking footage is the main gap (0.17 no_helmet recall on our own frames). The next step is more labelled local frames.
- **Test footage:** the system was tested on stock clips, not on site cameras. Workers in caps or sun hats, or bent over, are sometimes missed or mislabelled.
- **Tracking accuracy was not measured:** there was no labelled tracking clip, so MOTA and IDF1 are not reported. `pipeline/eval_tracking.py` is ready for when one exists.
- **False-alarm rate:** less than a minute of compliant footage was available. At least an hour is needed to confirm the target of fewer than 2 false alarms per hour.

## Reports

- [Final report, IEEE format, Deliverables 1 and 2](docs/PPE_Final_Report_IEEE.pdf)
- [Deliverable 1 technical note](docs/PPE_Deliverable1_Technical_Note.pdf)

## Acknowledgements and licence

- [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLO26, RT-DETR, ByteTrack), [OpenVINO](https://github.com/openvinotoolkit/openvino) and NNCF, and [Streamlit](https://streamlit.io).
- **Datasets:** Ultralytics Construction-PPE, Roboflow Construction Hazard Detection, and test clips from [Pexels](https://www.pexels.com), each under its own licence.
- **This project's licence:** it builds on Ultralytics, which is AGPL-3.0, so the project is released under the [GNU AGPL-3.0](LICENSE) as well.
