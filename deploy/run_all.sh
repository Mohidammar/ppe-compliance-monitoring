#!/usr/bin/env bash
# Runs every D2 measurement after optimise.py, in order. Usage (from the project root):
#   bash deploy/run_all.sh
set -u
PY="$USERPROFILE/ppe_env/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
MODEL=deploy/models/ov_int8_480/best_int8_openvino_model
R=deploy/results; mkdir -p $R footage/1080p

echo "== 1080p copies of the clips"
"$PY" - <<'EOF'
import cv2
from pathlib import Path
for p in sorted(Path("footage").glob("pexels_*.mp4")):
    dst = Path("footage/1080p") / p.name
    if dst.exists(): continue
    c = cv2.VideoCapture(str(p)); w, h, f = int(c.get(3)), int(c.get(4)), c.get(5)
    s = 1080 / min(w, h); W, H = int(round(w * s / 2) * 2), int(round(h * s / 2) * 2)
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), f, (W, H))
    while True:
        ok, im = c.read()
        if not ok: break
        out.write(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA))
    out.release(); print(dst, W, H, f)
EOF

echo "== robustness"
(cd deploy && "$PY" robustness.py --model "models/ov_int8_480/best_int8_openvino_model" --imgsz 480 \
   --data ../merged_ppe/data.yaml --out ../$R/stress --max-images 150) > $R/robustness_log.txt 2>&1
tail -3 $R/robustness_log.txt

echo "== system on each clip (alerts go to deploy/store)"
rm -rf deploy/store
run() {  # name source zones [extra]
  "$PY" deploy/ppe_system.py --model $MODEL --imgsz 480 --source "$2" ${3:+--zones "$3"} \
     --store deploy/store --stats $R/run_$1.json ${4:-} > $R/run_$1_log.txt 2>&1
  echo "$1: $(grep -o '"fps_end_to_end": [0-9.]*' $R/run_$1.json) $(grep -o '"alerts": [0-9]*' $R/run_$1.json)"
}
run violations footage/1080p/pexels_41633803.mp4 footage/zones_41633803.json "--save-video $R/demo_violations.mp4"
run compliant_a footage/1080p/pexels_5434223.mp4 ""
run compliant_b footage/1080p/pexels_8965526.mp4 footage/zones_8965526.json "--save-video $R/demo_compliant_b.mp4"
run night footage/1080p/pexels_4553807.mp4 footage/zones_4553807.json "--save-video $R/demo_night.mp4"

echo "== scaling 1/2/4 streams"
"$PY" deploy/scaling.py --model $MODEL --imgsz 480 --source footage/1080p/pexels_5434223.mp4 --frames 150 --out $R/scaling \
   > $R/scaling_log.txt 2>&1
tail -4 $R/scaling_log.txt
echo "== done"
