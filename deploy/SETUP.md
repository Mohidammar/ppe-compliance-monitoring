# PPE Compliance Monitor: Setup Guide for Site Technicians

This guide installs and runs the PPE monitor on one Windows laptop or PC. You need no internet after
installation, and no video leaves the computer.

## 1. What you need

| Item | Minimum |
|---|---|
| Computer | Windows 10/11, Intel Core i5/i7 (8th gen or newer), 8 GB RAM, 5 GB free disk |
| Software | Python 3.9 to 3.11 (python.org, tick "Add Python to PATH" during install) |
| Camera | Any CCTV camera with an RTSP stream, a USB webcam, or a recorded video file |
| Files from the team | the `deploy` folder, the `pipeline` folder, and `models/ov_int8_480` |

## 2. Install (once, about 15 minutes, needs internet)

Open **PowerShell** and run each line:

```powershell
mkdir C:\ppe
```

Copy the `deploy` and `pipeline` folders into `C:\ppe`. Keep the path short: Windows limits paths to
260 characters, and a long folder path stops ONNX Runtime from loading.

```powershell
cd C:\ppe
python -m venv venv
.\venv\Scripts\python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
.\venv\Scripts\python -m pip install -r deploy\requirements.txt
```

**Check:** this should print `ok`:

```powershell
.\venv\Scripts\python -c "import ultralytics, openvino, streamlit; print('ok')"
```

## 3. Mark the danger zones (once per camera)

```powershell
cd C:\ppe\deploy
..\venv\Scripts\python draw_zones.py --source "rtsp://user:pass@CAMERA-IP/stream" --out zones.json
```

A camera frame opens. Click the corners of each danger zone.

- **n:** finish the zone and start the next one
- **u:** undo the last corner
- **s:** save and quit

A worker counts as inside a zone when their feet (the bottom centre of their box) are inside it.

## 4. Start the monitor

```powershell
..\venv\Scripts\python ppe_system.py --model models\ov_int8_480\best_int8_openvino_model --imgsz 480 --source "rtsp://user:pass@CAMERA-IP/stream" --zones zones.json --store C:\ppe\store
```

- For a USB camera use `--source 0`. For a recorded file use `--source site.mp4 --realtime`.
- Add `--show` to open a live window. Press `q` to stop.
- Alerts print in the console as they happen, for example: `ALERT track 7 no_helmet in danger_zone_A`.

## 5. Open the dashboard

Open a **second** PowerShell window:

```powershell
cd C:\ppe\deploy
$env:PPE_DASH_PASSWORD = "choose-a-password"
..\venv\Scripts\streamlit run dashboard.py --server.address 127.0.0.1 -- --store C:\ppe\store
```

Your browser opens at `http://127.0.0.1:8501`. The dashboard shows:

- the live view, with faces blurred
- every alert, with its snapshot, time, zone and track ID
- buttons for the safety officer to mark each alert as **Confirm** or **False alarm**
- a **Video source** list with **Start** and **Stop**: plays any video in `footage/1080p` through the system in real time, for demos or for checking recorded footage (it uses `--store` of the dashboard)

`127.0.0.1` means only this computer can open the dashboard.

## 6. Settings you may change

| Option | Default | Meaning |
|---|---|---|
| `--alert-after` | 3 | Seconds a violation must last inside a zone before an alert is raised |
| `--window` | 1 | Seconds of detections that are smoothed before a status is trusted |
| `--ppe-conf` | 0.25 | Minimum confidence for a helmet or vest detection |
| `--enhance` | auto | Low-light enhancement. `auto` switches on only for dark frames (night, shade) |
| `--retention-days` | 30 | Alerts and snapshots older than this are deleted automatically |

## 7. Data kept and who can see it

- **Stored:** alert rows (time, track ID, zone, violation) and snapshots, with every head blurred
  before saving. Raw video is never saved.
- **Location:** `C:\ppe\store`. Keep it on this computer only.
- **Access:** only the site safety officer, through the password-protected dashboard on this computer.
- **Retention:** 30 days, then deleted automatically. Change this with `--retention-days`.

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `cannot open rtsp://...` | Check the camera IP, user and password in VLC (Media → Open Network Stream) |
| `DLL load failed ... filename too long` | Move the folder to a shorter path such as `C:\ppe` |
| FPS below 10 | Use `models\ov_int8_480` with `--imgsz 480`, and close other programs |
| Many false alarms at night | Keep `--enhance auto`, and raise `--alert-after` to 4–5 |
| Dashboard empty | Check that the monitor and the dashboard use the same `--store` folder |
