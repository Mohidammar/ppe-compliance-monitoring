"""
Local safety dashboard (D2 task 4). Reads the store written by ppe_system.py.

Run (only reachable from this computer):
  streamlit run dashboard.py --server.address 127.0.0.1 -- --store store

Shows the live (head-blurred) view, every alert with its blurred snapshot, timestamp, zone and
track ID, and lets the safety officer mark each alert as a true or false alarm. The false-alarm
rate per hour = alerts marked false / hours of footage processed.

The "Video source" picker starts ppe_system.py on any clip in the footage folder (and stops the one
already writing to this store), so the operator can switch feeds without a terminal.

Access: set the environment variable PPE_DASH_PASSWORD to require a password.
"""
import argparse, json, os, sqlite3, subprocess, sys
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd
import psutil
import streamlit as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ap = argparse.ArgumentParser()
ap.add_argument("--store", default="store")
ap.add_argument("--footage", default=str(ROOT / "footage" / "1080p"), help="folder of videos offered as live sources")
ap.add_argument("--zones-dir", default=str(ROOT / "footage"), help="zones_<clip id>.json files for those videos")
ap.add_argument("--model", default=str(HERE / "models" / "ov_int8_480" / "best_int8_openvino_model"))
ap.add_argument("--imgsz", type=int, default=480)
ap.add_argument("--max-minutes", type=float, default=30, help="a started feed stops by itself after this long")
args, _ = ap.parse_known_args(sys.argv[1:])
STORE = Path(args.store).resolve()
DB = STORE / "alerts.db"

st.set_page_config(page_title="PPE compliance monitor", layout="wide")

# ---------------------------------------------------------------- access
pw = os.environ.get("PPE_DASH_PASSWORD")
if pw and not st.session_state.get("ok"):
    entered = st.text_input("Password", type="password")
    if entered == pw:
        st.session_state.ok = True
        st.rerun()
    st.stop()

if not DB.exists():
    st.info(f"No alerts store yet at {STORE.resolve()}. Start ppe_system.py with --store {STORE}.")
    st.stop()


def q(sql, params=()):
    with sqlite3.connect(str(DB)) as con:
        return pd.read_sql_query(sql, con, params=params)


def set_review(alert_id, value):
    with sqlite3.connect(str(DB)) as con:
        con.execute("UPDATE alerts SET review=? WHERE id=?", (value, alert_id))


# --------------------------------------------------------- feed control
CLIP_NAMES = {   # descriptions of the demo clips; any other video in the folder is listed by file name
    "pexels_41633803": "Rooftop site, workers without PPE (alerts expected)",
    "pexels_8965526": "Two compliant workers at an excavation (no alerts expected)",
    "pexels_5434223": "Compliant workers indoors (no alerts expected)",
    "pexels_4553807": "Night aerial scene (low-light enhancement switches on)",
}


def list_clips():
    folder = Path(args.footage)
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv"))


def zones_for(clip):
    for name in (f"zones_{clip.stem.split('_')[-1]}.json", f"zones_{clip.stem}.json"):
        z = Path(args.zones_dir) / name
        if z.exists():
            return z
    return None


def monitors():
    """ppe_system.py processes writing to this store, however they were started (dashboard or launcher)."""
    found = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = p.info["cmdline"] or []
            if not any(c.endswith("ppe_system.py") for c in cmd) or "--store" not in cmd:
                continue
            store = Path(cmd[cmd.index("--store") + 1])
            if not store.is_absolute():
                store = Path(p.cwd()) / store
            if store.resolve() == STORE:
                found.append((p, Path(cmd[cmd.index("--source") + 1]).name if "--source" in cmd else "?"))
        except (psutil.Error, ValueError, IndexError, OSError):
            continue
    return found


def stop_monitors():
    procs = [p for p, _ in monitors()]
    for p in procs:
        try:
            p.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(procs, timeout=5)


def start_monitor(clip):
    stop_monitors()
    for f in ("live.jpg", "live_stats.json"):
        try:
            (STORE / f).unlink()
        except OSError:
            pass
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    cmd = [sys.executable, str(HERE / "ppe_system.py"), "--model", args.model, "--imgsz", str(args.imgsz),
           "--source", str(clip), "--store", str(STORE), "--realtime", "--loop",
           "--bench-frames", str(int(fps * 60 * args.max_minutes))]
    z = zones_for(clip)
    if z:
        cmd += ["--zones", str(z)]
    log = open(STORE / "monitor_log.txt", "w")
    subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT),
                     env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


st.title("PPE compliance monitor")
st.caption("Local only. Faces are blurred in every stored image. Raw video is never stored.")

clips = list_clips()
running = monitors()
playing = running[0][1] if running else None
if clips:
    names = [c.name for c in clips]
    c1, c2, c3 = st.columns([5, 1, 1], vertical_alignment="bottom")
    pick = c1.selectbox("Video source", range(len(clips)),
                        index=names.index(playing) if playing in names else 0,
                        format_func=lambda i: f"{CLIP_NAMES.get(clips[i].stem, clips[i].stem)}  ({clips[i].name})")
    if c2.button("Start", type="primary", width="stretch"):
        start_monitor(clips[pick])
        st.rerun()
    if c3.button("Stop", width="stretch"):
        stop_monitors()
        st.rerun()
    if playing:
        st.caption(f"Now playing: **{CLIP_NAMES.get(Path(playing).stem, playing)}** ({playing}), looping in real time. "
                   f"It stops by itself after {args.max_minutes:.0f} minutes.")
    else:
        st.caption("No feed running. Pick a video and press Start.")
else:
    st.caption(f"No videos found in {args.footage}.")

# ------------------------------------------------------------- live view
live = st.container()


@st.fragment(run_every=1.0)
def live_panel():
    img, stats_f = STORE / "live.jpg", STORE / "live_stats.json"
    c1, c2 = st.columns([3, 1])
    if img.exists():
        try:
            from PIL import Image
            with Image.open(img) as im:
                portrait = im.height > im.width
            # a vertical (phone) video at full column width would run off the screen
            c1.image(str(img), caption="Live view (heads blurred)", width=420 if portrait else "stretch")
        except Exception:
            pass
    else:
        c1.info("Starting the feed: the model takes up to a minute to load, then the video appears here.")
    if stats_f.exists():
        try:
            s = json.loads(stats_f.read_text())
        except Exception:
            s = {}
        try:
            age = (datetime.now() - datetime.fromisoformat(s["updated"])).total_seconds()
            if age > 10:
                c1.warning("This is the last frame of a feed that has stopped. Pick a video and press Start.")
        except Exception:
            pass
        c2.metric("End-to-end FPS", s.get("fps", "-"))
        c2.metric("Workers tracked", s.get("tracks", "-"))
        c2.metric("Alerts this run", s.get("alerts", "-"))
        c2.metric("Memory (MB)", s.get("rss_mb", "-"))
        if s.get("stage_ms"):
            c2.markdown("**Latency per stage (ms)**  \n" +
                        "  \n".join(f"{k}: {v:.1f}" for k, v in s["stage_ms"].items()))
        c2.caption(f"updated {s.get('updated', '-')}")


with live:
    live_panel()

# ------------------------------------------------------------- summary
runs = q("SELECT * FROM runs ORDER BY started_utc DESC")
alerts = q("SELECT * FROM alerts ORDER BY id DESC")

with st.sidebar:
    st.header("Filters")
    run_opts = ["all"] + runs["run_id"].tolist()
    run_sel = st.selectbox("Run", run_opts)
    viol_sel = st.multiselect("Violation", sorted(alerts["violation"].dropna().unique().tolist()))
    zone_sel = st.multiselect("Zone", sorted(alerts["zone"].dropna().unique().tolist()))
    show_reviewed = st.checkbox("Show reviewed alerts", True)
    st.divider()
    st.caption("Retention: alerts and snapshots older than the configured period "
               "(default 30 days) are deleted automatically.")
    st.download_button("Export alert log (CSV, no images)", alerts.drop(columns=["snapshot", "crop"]).to_csv(index=False),
                       "alerts.csv", "text/csv")

@st.fragment(run_every=5.0)   # new alerts appear on their own while the monitor runs
def alerts_panel():
    runs = q("SELECT * FROM runs ORDER BY started_utc DESC")
    alerts = q("SELECT * FROM alerts ORDER BY id DESC")
    f = alerts.copy()
    r = runs.copy()
    if run_sel != "all":
        f, r = f[f.run_id == run_sel], r[r.run_id == run_sel]
    if viol_sel:
        f = f[f.violation.isin(viol_sel)]
    if zone_sel:
        f = f[f.zone.isin(zone_sel)]

    hours = r["footage_s"].sum() / 3600 if len(r) else 0
    false_n = int((f.review == "false").sum())
    true_n = int((f.review == "true").sum())
    k = st.columns(6)
    k[0].metric("Alerts", len(f))
    k[1].metric("Footage processed (h)", f"{hours:.2f}")
    k[2].metric("Alerts per hour", f"{len(f) / hours:.1f}" if hours else "-")
    k[3].metric("Reviewed", f"{true_n + false_n} / {len(f)}")
    k[4].metric("False alarms", false_n)
    k[5].metric("False alarms per hour", f"{false_n / hours:.2f}" if hours else "-",
                help="Target from the brief: fewer than 2 per hour. Counts only alerts marked false.")

    if len(f):
        c1, c2 = st.columns(2)
        c1.bar_chart(f.groupby("violation").size().rename("alerts"))
        c2.bar_chart(f.groupby("zone").size().rename("alerts"))

    # --------------------------------------------------------------- alerts
    st.subheader("Alerts")
    view = f if show_reviewed else f[f.review.isna()]
    if view.empty:
        st.write("No alerts match the filters.")
    for _, a in view.head(30).iterrows():
        with st.container(border=True):
            c1, c2, c3 = st.columns([1, 2, 1])
            crop = STORE / "snapshots" / str(a.crop)
            if a.crop and crop.exists():
                c1.image(str(crop), width="stretch")
            c2.markdown(f"**#{a.id}  {a.violation.replace('_', ' ')}**  \n"
                        f"Track ID **{a.track_id}**, zone **{a.zone}**  \n"
                        f"{pd.to_datetime(a.ts_utc).tz_convert(None).strftime('%Y-%m-%d %H:%M:%S')} UTC, "
                        f"video time {a.video_time_s:.1f} s, lasted {a.duration_s:.1f} s before alert  \n"
                        f"Run {a.run_id}")
            snap = STORE / "snapshots" / str(a.snapshot)
            if snap.exists():
                with c2.expander("Full snapshot"):
                    st.image(str(snap), width="stretch")
            status = {"true": "Confirmed", "false": "False alarm"}.get(a.review, "Not reviewed")
            c3.write(status)
            if c3.button("Confirm", key=f"t{a.id}"):
                set_review(int(a.id), "true"); st.rerun()
            if c3.button("False alarm", key=f"f{a.id}"):
                set_review(int(a.id), "false"); st.rerun()



alerts_panel()

with st.expander("Runs"):
    st.dataframe(runs, width="stretch")
