"""
Pure-Python logic for the PPE pipeline (no model, no OpenCV), so it can be unit-tested.

  associate()          PPE boxes -> persons (box-overlap rule, one-to-one)
  point_in_polygon()   danger-zone test on a worker's foot point
  ViolationMonitor     per-track smoothing + zone timer -> one alert per violation

Boxes are (x1, y1, x2, y2) in pixels.
"""
from collections import deque
from dataclasses import dataclass, field

HEAD_CLASSES = ("helmet", "no_helmet")
TORSO_CLASSES = ("vest", "no_vest")


# ---------------------------------------------------------------- geometry
def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def region(person, top, bottom):
    """Horizontal band of a person box, as fractions of its height from the top."""
    x1, y1, x2, y2 = person
    h = y2 - y1
    return (x1, y1 + top * h, x2, y1 + bottom * h)


def point_in_polygon(pt, poly):
    """Ray casting. poly = [(x, y), ...]; points on the edge count as inside."""
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        xa, ya = poly[i]
        xb, yb = poly[(i + 1) % n]
        # on a horizontal/sloped edge
        if min(ya, yb) <= y <= max(ya, yb) and min(xa, xb) <= x <= max(xa, xb):
            cross = (xb - xa) * (y - ya) - (yb - ya) * (x - xa)
            if abs(cross) < 1e-9:
                return True
        if (ya > y) != (yb > y):
            xi = xa + (y - ya) * (xb - xa) / (yb - ya)
            if x < xi:
                inside = not inside
    return inside


def foot_point(person):
    return ((person[0] + person[2]) / 2, person[3])


# ------------------------------------------------------------- association
@dataclass
class AssocConfig:
    head_band: tuple = (0.0, 0.35)    # head region: top 35% of the person box
    torso_band: tuple = (0.15, 0.75)  # torso region
    min_overlap: float = 0.5          # share of the PPE box that must lie in the region


def _assign(persons, ppe, band, min_overlap):
    """Greedy one-to-one: highest overlap share first.
    persons: {pid: box}; ppe: [(cls, box, conf)]. Returns {pid: (cls, conf)}."""
    pairs = []
    for j, (cls, box, conf) in enumerate(ppe):
        a = area(box)
        if a <= 0:
            continue
        for pid, pbox in persons.items():
            share = intersection(box, region(pbox, *band)) / a
            if share >= min_overlap:
                pairs.append((share, conf, j, pid))
    pairs.sort(key=lambda p: (p[0], p[1]), reverse=True)
    used_ppe, used_person, out = set(), set(), {}
    for share, conf, j, pid in pairs:
        if j in used_ppe or pid in used_person:
            continue
        used_ppe.add(j)
        used_person.add(pid)
        out[pid] = (ppe[j][0], conf)
    return out


def associate(persons, detections, cfg=AssocConfig()):
    """persons: {pid: box}; detections: [(cls_name, box, conf)] of PPE boxes.
    Returns {pid: {'helmet': True/False/None, 'vest': True/False/None}}
      True = wearing, False = missing, None = not visible this frame."""
    heads = [d for d in detections if d[0] in HEAD_CLASSES]
    torsos = [d for d in detections if d[0] in TORSO_CLASSES]
    h = _assign(persons, heads, cfg.head_band, cfg.min_overlap)
    t = _assign(persons, torsos, cfg.torso_band, cfg.min_overlap)
    out = {}
    for pid in persons:
        out[pid] = {
            "helmet": None if pid not in h else h[pid][0] == "helmet",
            "vest": None if pid not in t else t[pid][0] == "vest",
        }
    return out


# ------------------------------------------------------- violation monitor
@dataclass
class MonitorConfig:
    fps: float = 25.0
    window_s: float = 1.0     # smoothing window for each status
    min_obs: int = 5          # observations needed in the window before a status is trusted
    alert_after_s: float = 3.0
    rearm_after_s: float = 2.0  # compliant / outside this long before the same violation can alert again
    forget_after_s: float = 5.0  # drop a track not seen for this long


@dataclass
class _Item:                 # one violation type (helmet or vest) of one track
    obs: deque
    status: object = None    # smoothed: True wearing, False missing, None unknown
    start: float = None      # time the in-zone violation began
    alerted: bool = False
    clear_since: float = None


@dataclass
class _Track:
    items: dict = field(default_factory=dict)
    last_seen: float = 0.0


class ViolationMonitor:
    KINDS = {"helmet": "no_helmet", "vest": "no_vest"}

    def __init__(self, zones, cfg=MonitorConfig()):
        """zones: {name: [(x, y), ...]} in pixels."""
        self.zones = zones
        self.cfg = cfg
        self.tracks = {}
        n = max(1, round(cfg.window_s * cfg.fps))
        self._n = n

    def _smooth(self, item):
        seen = [o for o in item.obs if o is not None]
        if len(seen) >= self.cfg.min_obs:
            yes = sum(seen)
            item.status = yes >= len(seen) - yes   # tie -> wearing (avoid false alarms)
        return item.status

    def zone_of(self, box):
        p = foot_point(box)
        for name, poly in self.zones.items():
            if point_in_polygon(p, poly):
                return name
        return None

    def update(self, frame_idx, persons, status):
        """persons: {tid: box}; status: associate() output for the same ids.
        Returns (alerts, view): alerts = list of dicts raised on this frame;
        view = {tid: {'helmet','vest','zone','timers'}} for drawing."""
        t = frame_idx / self.cfg.fps
        alerts, view = [], {}
        for tid, box in persons.items():
            tr = self.tracks.setdefault(tid, _Track())
            tr.last_seen = t
            zone = self.zone_of(box)
            v = {"zone": zone, "timers": {}}
            for kind, label in self.KINDS.items():
                it = tr.items.setdefault(kind, _Item(obs=deque(maxlen=self._n)))
                it.obs.append(status.get(tid, {}).get(kind))
                s = self._smooth(it)
                v[kind] = s
                violating = zone is not None and s is False
                if violating:
                    it.clear_since = None
                    if it.start is None:
                        it.start = t
                    v["timers"][label] = t - it.start
                    if not it.alerted and t - it.start >= self.cfg.alert_after_s:
                        it.alerted = True
                        alerts.append({"time_s": round(t, 2), "frame": frame_idx, "track_id": tid,
                                       "violation": label, "zone": zone,
                                       "duration_s": round(t - it.start, 2),
                                       "box": [round(c, 1) for c in box]})
                else:
                    it.start = None
                    if it.alerted:
                        if it.clear_since is None:
                            it.clear_since = t
                        elif t - it.clear_since >= self.cfg.rearm_after_s:
                            it.alerted, it.clear_since = False, None
            view[tid] = v
        for tid in [k for k, tr in self.tracks.items() if t - tr.last_seen > self.cfg.forget_after_s]:
            del self.tracks[tid]
        return alerts, view
