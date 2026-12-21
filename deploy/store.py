"""
Privacy-safe storage for alerts (D2 tasks 4 and 5).

* Every stored image is face-blurred first: the head band of EVERY person box (not only the
  worker in violation) is blurred, so no identifiable face is ever written to disk.
  A head band derived from the person box is used instead of a face detector because CCTV
  faces at 4-8 m are often too small or side-on for a face detector to find; blurring the
  whole head region never misses one.
* Raw frames are never stored. Only blurred snapshots and alert rows.
* Retention: alerts and snapshots older than `retention_days` are deleted when the system
  or the dashboard starts (and once an hour while running).

SQLite file: <store>/alerts.db
  alerts(id, ts_utc, run_id, source, video_time_s, frame, track_id, violation, zone,
         duration_s, box, snapshot, crop, review)        review: NULL | 'true' | 'false'
  runs(run_id, started_utc, source, model, footage_s, frames, fps_e2e, alerts)
"""
import json, sqlite3, time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2

HEAD_BAND = 0.25   # top 25% of the person box (head and neck)
PAD = 0.15         # widen the band by 15% each side


def blur_heads(frame, person_boxes):
    """Return a copy of frame with the head region of every person box pixelated + blurred."""
    out = frame.copy()
    H, W = out.shape[:2]
    for x1, y1, x2, y2 in person_boxes:
        w, h = x2 - x1, y2 - y1
        if w <= 1 or h <= 1:
            continue
        hx1 = int(max(0, x1 - PAD * w)); hx2 = int(min(W, x2 + PAD * w))
        hy1 = int(max(0, y1 - PAD * h * HEAD_BAND)); hy2 = int(min(H, y1 + HEAD_BAND * h))
        roi = out[hy1:hy2, hx1:hx2]
        if roi.size == 0:
            continue
        # pixelate then blur: irreversible at these sizes
        small = cv2.resize(roi, (max(1, roi.shape[1] // 12), max(1, roi.shape[0] // 12)), interpolation=cv2.INTER_LINEAR)
        roi = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
        k = max(3, (min(roi.shape[:2]) // 3) | 1)
        out[hy1:hy2, hx1:hx2] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


class AlertStore:
    def __init__(self, root, retention_days=30):
        self.root = Path(root)
        self.snaps = self.root / "snapshots"
        self.snaps.mkdir(parents=True, exist_ok=True)
        self.retention_days = retention_days
        self.db = sqlite3.connect(str(self.root / "alerts.db"), check_same_thread=False)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS alerts(
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts_utc TEXT, run_id TEXT, source TEXT,
            video_time_s REAL, frame INTEGER, track_id INTEGER, violation TEXT, zone TEXT,
            duration_s REAL, box TEXT, snapshot TEXT, crop TEXT, review TEXT);
        CREATE TABLE IF NOT EXISTS runs(
            run_id TEXT PRIMARY KEY, started_utc TEXT, source TEXT, model TEXT,
            footage_s REAL, frames INTEGER, fps_e2e REAL, alerts INTEGER);
        """)
        self.db.commit()
        self._last_purge = 0.0
        self.purge()

    def purge(self):
        """Delete alerts (and their image files) older than the retention period."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=self.retention_days)).isoformat()
        old = self.db.execute("SELECT snapshot, crop FROM alerts WHERE ts_utc < ?", (cutoff,)).fetchall()
        for snap, crop in old:
            for f in (snap, crop):
                if f:
                    (self.snaps / f).unlink(missing_ok=True)
        self.db.execute("DELETE FROM alerts WHERE ts_utc < ?", (cutoff,))
        self.db.execute("DELETE FROM runs WHERE started_utc < ?", (cutoff,))
        self.db.commit()
        self._last_purge = time.time()
        return len(old)

    def start_run(self, run_id, source, model):
        self.db.execute("INSERT OR REPLACE INTO runs VALUES(?,?,?,?,?,?,?,?)",
                        (run_id, datetime.now(timezone.utc).isoformat(), str(source), str(model), 0.0, 0, 0.0, 0))
        self.db.commit()

    def update_run(self, run_id, footage_s, frames, fps_e2e, alerts):
        self.db.execute("UPDATE runs SET footage_s=?, frames=?, fps_e2e=?, alerts=? WHERE run_id=?",
                        (footage_s, frames, fps_e2e, alerts, run_id))
        self.db.commit()
        if time.time() - self._last_purge > 3600:
            self.purge()

    def add(self, run_id, source, alert, frame, person_boxes, annotate=None):
        """Blur every head in the frame, save the full snapshot and a crop of the worker, insert the row.
        annotate(img) -> img, if given, draws boxes/labels AFTER blurring (so labels stay readable)."""
        safe = blur_heads(frame, person_boxes)
        if annotate is not None:
            safe = annotate(safe)
        ts = datetime.now(timezone.utc)
        stem = f"{ts.strftime('%Y%m%dT%H%M%S%f')}_id{alert['track_id']}_{alert['violation']}"
        snap, crop = f"{stem}.jpg", f"{stem}_crop.jpg"
        cv2.imwrite(str(self.snaps / snap), safe, [cv2.IMWRITE_JPEG_QUALITY, 85])
        x1, y1, x2, y2 = [int(v) for v in alert["box"]]
        H, W = safe.shape[:2]
        px, py = int(0.2 * (x2 - x1)), int(0.1 * (y2 - y1))
        c = safe[max(0, y1 - py):min(H, y2 + py), max(0, x1 - px):min(W, x2 + px)]
        if c.size:
            cv2.imwrite(str(self.snaps / crop), c, [cv2.IMWRITE_JPEG_QUALITY, 90])
        else:
            crop = None
        self.db.execute(
            "INSERT INTO alerts(ts_utc, run_id, source, video_time_s, frame, track_id, violation, zone,"
            " duration_s, box, snapshot, crop, review) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,NULL)",
            (ts.isoformat(), run_id, str(source), alert["time_s"], alert["frame"], alert["track_id"],
             alert["violation"], alert["zone"], alert["duration_s"], json.dumps(alert["box"]), snap, crop))
        self.db.commit()
        return snap

    def close(self):
        self.db.close()
