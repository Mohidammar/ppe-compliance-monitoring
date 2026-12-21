"""Gather every D2 result file into deploy/results/results.json for the report."""
import csv, json, sqlite3
from pathlib import Path

R = Path("deploy/results")
out = {}


def rows(p):
    p = Path(p)
    return list(csv.DictReader(open(p))) if p.exists() else []


out["optimisation"] = rows("deploy/models/optimisation.csv")
out["robustness"] = rows(R / "stress/robustness.csv")
out["weakest"] = (R / "stress/weakest.txt").read_text().strip() if (R / "stress/weakest.txt").exists() else None
out["scaling"] = rows(R / "scaling/scaling.csv")
out["runs"] = {}
for f in sorted(R.glob("run_*.json")):
    out["runs"][f.stem[4:]] = json.loads(f.read_text())

db = Path("deploy/store/alerts.db")
if db.exists():
    con = sqlite3.connect(str(db))
    out["alerts"] = [dict(zip([c[0] for c in con.execute("SELECT * FROM alerts").description], r))
                     for r in con.execute("SELECT * FROM alerts")]
    con.close()
else:
    out["alerts"] = []

# false alarms: clips where every worker wears full PPE -> any alert there is false by construction
compliant = [k for k in out["runs"] if k.startswith("compliant")]
fa = sum(out["runs"][k]["alerts"] for k in compliant)
secs = sum(out["runs"][k]["footage_s"] for k in compliant)
out["false_alarms"] = {"clips": compliant, "alerts": fa, "footage_s": secs,
                       "per_hour": (fa / secs * 3600) if secs else None}
(R / "results.json").write_text(json.dumps(out, indent=2, default=str))
print(json.dumps({k: (v if k != "alerts" else len(v)) for k, v in out.items()}, indent=1, default=str)[:4000])
