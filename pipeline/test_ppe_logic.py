"""Run: python test_ppe_logic.py   (or pytest)"""
from ppe_logic import (AssocConfig, MonitorConfig, ViolationMonitor, associate,
                       point_in_polygon)


def test_association_single_worker():
    persons = {1: (100, 100, 200, 400)}
    dets = [("helmet", (130, 100, 170, 140), 0.9), ("no_vest", (110, 180, 190, 300), 0.8)]
    assert associate(persons, dets) == {1: {"helmet": True, "vest": False}}


def test_association_overlapping_workers():
    # worker 2 stands partly in front of worker 1; their boxes overlap
    persons = {1: (100, 100, 220, 400), 2: (180, 120, 300, 420)}
    dets = [
        ("no_helmet", (120, 100, 160, 140), 0.9),   # head of worker 1 (only inside 1's box)
        ("helmet", (215, 120, 255, 160), 0.9),      # head of worker 2 (inside both boxes, but only 2's head band)
        ("vest", (190, 200, 290, 320), 0.8),        # torso of worker 2
    ]
    s = associate(persons, dets)
    assert s[1]["helmet"] is False
    assert s[2]["helmet"] is True
    assert s[2]["vest"] is True
    assert s[1]["vest"] is None          # one vest is never shared by two workers


def test_association_ignores_ppe_outside_head_band():
    persons = {1: (100, 100, 200, 400)}
    dets = [("helmet", (130, 350, 170, 390), 0.9)]   # helmet held at the hip
    assert associate(persons, dets)[1]["helmet"] is None


def test_point_in_polygon():
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), sq)
    assert not point_in_polygon((15, 5), sq)
    assert point_in_polygon((10, 5), sq)     # on the edge


def _run(monitor, frames, box, helmet, start=0):
    alerts = []
    for f in range(start, start + frames):
        a, _ = monitor.update(f, {7: box}, {7: {"helmet": helmet, "vest": True}})
        alerts += a
    return alerts


def test_one_alert_after_3s_in_zone():
    zone = {"A": [(0, 0), (1000, 0), (1000, 1000), (0, 1000)]}
    m = ViolationMonitor(zone, MonitorConfig(fps=25))
    alerts = _run(m, 25 * 10, (100, 100, 200, 400), False)      # 10 s without helmet
    assert len(alerts) == 1
    a = alerts[0]
    assert a["violation"] == "no_helmet" and a["zone"] == "A" and a["track_id"] == 7
    # status needs min_obs=5 frames, then 3 s -> alert near 3.16 s
    assert 3.0 <= a["time_s"] <= 3.5


def test_no_alert_outside_zone():
    zone = {"A": [(500, 500), (900, 500), (900, 900), (500, 900)]}
    m = ViolationMonitor(zone, MonitorConfig(fps=25))
    assert _run(m, 25 * 10, (100, 100, 200, 400), False) == []


def test_short_violation_no_alert():
    zone = {"A": [(0, 0), (1000, 0), (1000, 1000), (0, 1000)]}
    m = ViolationMonitor(zone, MonitorConfig(fps=25))
    assert _run(m, 50, (100, 100, 200, 400), False) == []        # 2 s only


def test_flicker_is_smoothed():
    zone = {"A": [(0, 0), (1000, 0), (1000, 1000), (0, 1000)]}
    m = ViolationMonitor(zone, MonitorConfig(fps=25))
    alerts = []
    for f in range(25 * 10):               # helmet worn, detector says "no_helmet" every 4th frame
        a, _ = m.update(f, {7: (100, 100, 200, 400)}, {7: {"helmet": f % 4 != 0, "vest": True}})
        alerts += a
    assert alerts == []


def test_rearm_after_compliance():
    zone = {"A": [(0, 0), (1000, 0), (1000, 1000), (0, 1000)]}
    m = ViolationMonitor(zone, MonitorConfig(fps=25))
    box = (100, 100, 200, 400)
    first = _run(m, 25 * 5, box, False)
    assert len(first) == 1
    _run(m, 25 * 4, box, True, start=25 * 5)                    # puts helmet on for 4 s
    second = _run(m, 25 * 5, box, False, start=25 * 9)          # takes it off again
    assert len(second) == 1


def test_brief_compliance_does_not_rearm():
    zone = {"A": [(0, 0), (1000, 0), (1000, 1000), (0, 1000)]}
    m = ViolationMonitor(zone, MonitorConfig(fps=25))
    box = (100, 100, 200, 400)
    assert len(_run(m, 25 * 5, box, False)) == 1
    _run(m, 25, box, True, start=25 * 5)                        # 1 s compliant (< 2 s rearm)
    assert _run(m, 25 * 5, box, False, start=25 * 6) == []


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} tests passed")
