"""
Mark danger zones on a camera view and save them as zones.json (normalised 0-1 coordinates,
so the same file works at any resolution).

  python draw_zones.py --source site.mp4 --out zones.json

Mouse: left-click adds a corner.   Keys: n = finish this zone and start the next,
u = undo last corner, s = save and quit, q = quit without saving.
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file, camera index or image")
    ap.add_argument("--frame", type=int, default=0, help="which frame of the video to draw on")
    ap.add_argument("--out", default="zones.json")
    a = ap.parse_args()

    src = int(a.source) if a.source.isdigit() else a.source
    img = cv2.imread(a.source) if isinstance(src, str) and Path(a.source).suffix.lower() in (".jpg", ".png") else None
    if img is None:
        cap = cv2.VideoCapture(src)
        cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
        ok, img = cap.read()
        cap.release()
        if not ok:
            raise SystemExit(f"cannot read a frame from {a.source}")
    H, W = img.shape[:2]
    scale = min(1.0, 1280 / W)
    base = cv2.resize(img, (int(W * scale), int(H * scale)))

    zones, cur = [], []

    def click(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            cur.append((x / scale, y / scale))

    cv2.namedWindow("zones"); cv2.setMouseCallback("zones", click)
    while True:
        vis = base.copy()
        for i, z in enumerate(zones + ([cur] if cur else [])):
            pts = np.array([(int(x * scale), int(y * scale)) for x, y in z], np.int32)
            done = i < len(zones)
            cv2.polylines(vis, [pts], done, (0, 170, 255) if done else (0, 255, 255), 2)
            for p in pts:
                cv2.circle(vis, tuple(p), 4, (0, 255, 255), -1)
        cv2.putText(vis, f"zones: {len(zones)}   click=corner  n=next  u=undo  s=save  q=quit",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("zones", vis)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("u") and cur:
            cur.pop()
        elif k == ord("n") and len(cur) >= 3:
            zones.append(cur); cur = []
        elif k == ord("s"):
            if len(cur) >= 3:
                zones.append(cur)
            data = {"zones": [{"name": f"danger_zone_{chr(65 + i)}",
                               "polygon": [[round(x / W, 4), round(y / H, 4)] for x, y in z]}
                              for i, z in enumerate(zones)]}
            Path(a.out).write_text(json.dumps(data, indent=2))
            print(f"saved {len(zones)} zone(s) to {a.out}")
            break
        elif k == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
