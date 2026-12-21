"""
D2 bonus: frame rate and memory with 1, 2 and 4 simultaneous video streams on one machine.

Each stream is a separate ppe_system.py process (as it would be with one process per camera),
all started together on the same footage. CPU threads are split evenly between streams so
the processes do not fight over cores.

Example:
  python scaling.py --model models\\ov_int8_480\\best_int8_openvino_model --imgsz 480 --source site_1080p.mp4 --frames 500

Output: scaling.csv (streams, fps per stream, total fps, peak memory per stream and total, CPU use)
and a printed estimate of how many cameras one device can serve at >= --target-fps each.
"""
import argparse, csv, json, subprocess, sys, time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent


def run(n, a, out):
    procs, stats_files = [], []
    logical = psutil.cpu_count(logical=True)
    per = max(1, logical // n)                       # logical CPUs per stream
    threads = max(1, per // 2) if per > 1 else 1     # ~ physical cores per stream
    for i in range(n):
        lo = (i * per) % logical
        sf = out / f"streams{n}_s{i}.json"
        stats_files.append(sf)
        cmd = [sys.executable, str(HERE / "ppe_system.py"), "--model", a.model, "--imgsz", str(a.imgsz),
               "--source", a.source, "--bench-frames", str(a.frames), "--no-store", "--stats", str(sf),
               "--threads", str(threads), "--cpus", f"{lo}-{lo + per - 1}" if n > 1 else f"0-{logical - 1}"]
        if a.zones:
            cmd += ["--zones", a.zones]
        procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    sys_cpu, sys_mem = [], []
    psutil.cpu_percent(None)
    while any(p.poll() is None for p in procs):
        time.sleep(1.0)
        sys_cpu.append(psutil.cpu_percent(None))
        sys_mem.append(psutil.virtual_memory().used / 1e6)
    s = [json.loads(f.read_text()) for f in stats_files if f.exists()]
    if len(s) != n:
        raise SystemExit(f"{n - len(s)} stream(s) failed; run ppe_system.py by hand to see the error")
    fps = [x["fps_end_to_end"] for x in s]
    mem = [x["peak_mem_MB"] for x in s]
    return {"streams": n, "threads_per_stream": threads,
            "fps_per_stream_min": min(fps), "fps_per_stream_mean": sum(fps) / n, "fps_total": sum(fps),
            "peak_mem_per_stream_MB": max(mem), "peak_mem_total_MB": sum(mem),
            "system_cpu_percent_mean": round(sum(sys_cpu) / max(len(sys_cpu), 1), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--source", required=True)
    ap.add_argument("--zones")
    ap.add_argument("--frames", type=int, default=500)
    ap.add_argument("--streams", type=int, nargs="*", default=[1, 2, 4])
    ap.add_argument("--target-fps", type=float, default=10.0)
    ap.add_argument("--out", default="scaling")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    rows = []
    for n in a.streams:
        print(f"--- {n} stream(s) ---", flush=True)
        rows.append(run(n, a, out))
        print(rows[-1], flush=True)
    with open(out / "scaling.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)

    best = rows[-1]
    cams = int(best["fps_total"] // a.target_fps)
    ok = [r["streams"] for r in rows if r["fps_per_stream_min"] >= a.target_fps]
    print(f"\nTotal throughput at {best['streams']} streams: {best['fps_total']:.1f} fps "
          f"-> about {cams} camera(s) at >= {a.target_fps:g} fps each.")
    print(f"Stream counts that met {a.target_fps:g} fps per stream in this test: {ok or 'none'}")
    print(f"wrote {out / 'scaling.csv'}")


if __name__ == "__main__":
    main()
