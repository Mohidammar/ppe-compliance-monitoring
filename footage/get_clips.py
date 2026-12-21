"""
Downloads the four free Pexels test clips used in the demo and the D2 measurements, then makes the
1080p copies the system and the dashboard read (footage/1080p/). Run from the repository root:

    python footage/get_clips.py

The clips are under the Pexels licence (free to use, no attribution required); they are not
stored in this repository. Pages:
  41633803  rooftop site, workers without PPE  (alerts expected)
  8965526   https://www.pexels.com/video/construction-workers-walking-at-the-construction-site-8965526/
  5434223   https://www.pexels.com/video/workers-walking-in-construction-site-5434223/
  4553807   https://www.pexels.com/video/high-angle-shot-of-a-crowd-walking-in-the-middle-of-the-road-4553807/
"""
import urllib.request
from pathlib import Path

import cv2

CLIPS = ["41633803", "8965526", "5434223", "4553807"]
HERE = Path(__file__).resolve().parent


def download(vid):
    dst = HERE / f"pexels_{vid}.mp4"
    if dst.exists():
        return dst
    req = urllib.request.Request(f"https://www.pexels.com/download/video/{vid}/", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as r, open(dst, "wb") as f:
        f.write(r.read())
    print("downloaded", dst.name)
    return dst


def to_1080p(src):
    """Short side scaled to 1080 px, same frame rate (the D2 benchmark condition: one 1080p stream)."""
    dst = HERE / "1080p" / src.name
    if dst.exists():
        return
    dst.parent.mkdir(exist_ok=True)
    c = cv2.VideoCapture(str(src))
    w, h, fps = int(c.get(3)), int(c.get(4)), c.get(5)
    s = 1080 / min(w, h)
    W, H = int(round(w * s / 2) * 2), int(round(h * s / 2) * 2)
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    while True:
        ok, im = c.read()
        if not ok:
            break
        out.write(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA))
    out.release()
    print("1080p copy", dst.name, W, H, round(fps, 2))


if __name__ == "__main__":
    for v in CLIPS:
        to_1080p(download(v))
