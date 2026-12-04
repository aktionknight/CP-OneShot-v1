#!/usr/bin/env python3
"""Turn logs/index.json into a report table and headline numbers.

    python3 logs/summarize.py            # writes summary.md and summary.csv next to index.json
    python3 logs/summarize.py --since 2026-12-04

Standard library only. Rates count every logged run, including runs that
stopped early, so the denominators are honest.
"""
import argparse
import csv
import json
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))

COLUMNS = [
    ("run_id", lambda r: r["run_id"]),
    ("started_utc", lambda r: r["started_utc"]),
    ("script", lambda r: r.get("script")),
    ("prompt", lambda r: r.get("prompt")),
    ("parsed_object", lambda r: (r.get("parse") or {}).get("target_object")),
    ("parsed_action", lambda r: (r.get("parse") or {}).get("action")),
    ("part", lambda r: (r.get("parse") or {}).get("target_part")),
    ("avoid", lambda r: (r.get("parse") or {}).get("avoid_part")),
    ("detected", lambda r: (r.get("detection") or {}).get("label")),
    ("det_score", lambda r: _round((r.get("detection") or {}).get("score"), 2)),
    ("ml_accepted", lambda r: (r.get("ml_decision") or {}).get("accepted")),
    ("ml_confidence", lambda r: _round((r.get("ml_decision") or {}).get("confidence"), 3)),
    ("width_mm", lambda r: (r.get("object") or {}).get("width_mm")),
    ("tip_base_m", lambda r: _vec((r.get("grasp") or {}).get("tip_base_m"))),
    ("jaw_axis", lambda r: _vec((r.get("grasp") or {}).get("jaw_axis"), 2)),
    ("open_mm", lambda r: (r.get("grasp") or {}).get("open_mm")),
    ("close_mm", lambda r: (r.get("grasp") or {}).get("close_mm")),
    ("drift_px", lambda r: _round((r.get("drift_guard") or {}).get("max_shift_px"), 2)),
    ("ik_ok", lambda r: (r.get("plan") or {}).get("all_reachable")),
    ("plan_err_mm", lambda r: (r.get("accuracy") or {}).get("plan_mean_err_mm")),
    ("min_clear_mm", lambda r: (r.get("accuracy") or {}).get("plan_min_table_clearance_mm")),
    ("exec_reached", lambda r: (r.get("accuracy") or {}).get("exec_waypoints_reached")),
    ("exec_mean_err_mm", lambda r: (r.get("accuracy") or {}).get("exec_mean_err_mm")),
    ("exec_max_err_mm", lambda r: (r.get("accuracy") or {}).get("exec_max_err_mm")),
    ("status", lambda r: r.get("status")),
    ("grasp_outcome", lambda r: r.get("grasp_outcome")),
    ("failure_reason", lambda r: r.get("failure_reason")),
]


def _round(v, n):
    return round(v, n) if isinstance(v, (int, float)) else v


def _vec(v, n=3):
    return None if not v else "[" + ", ".join(f"{x:.{n}f}" for x in v) + "]"


def _cell(v):
    return "" if v is None else str(v).replace("|", "/").replace("\n", " ")


def headline(runs):
    n = len(runs)
    planned = [r for r in runs if (r.get("plan") or {}).get("all_reachable")]
    executed = [r for r in runs if r.get("execution")]
    complete = [r for r in executed if r["execution"].get("complete")]
    marked = [r for r in runs if r.get("grasp_outcome")]
    success = [r for r in marked if r["grasp_outcome"] == "success"]
    errs = [r["accuracy"]["exec_mean_err_mm"] for r in executed
            if isinstance((r.get("accuracy") or {}).get("exec_mean_err_mm"), (int, float))]

    def pct(a, b):
        return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "0/0"

    return [
        ("Runs logged", n),
        ("Targets written", pct(sum(1 for r in runs if r.get("grasp") is not None), n)),
        ("ML gate accepted", pct(sum(1 for r in runs if (r.get("ml_decision") or {}).get("accepted")), n)),
        ("IK plan fully reachable", pct(len(planned), n)),
        ("Executed", pct(len(executed), n)),
        ("Execution reached every waypoint", pct(len(complete), len(executed))),
        ("Grasp success (marked by a person)", pct(len(success), len(marked))),
        ("Mean execution error (mm)", round(sum(errs) / len(errs), 2) if errs else None),
        ("Status counts", dict(Counter(r.get("status") for r in runs))),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--index", default=os.path.join(HERE, "index.json"))
    ap.add_argument("--since", help="only runs started on or after this ISO date")
    a = ap.parse_args()
    runs = json.load(open(a.index, encoding="utf-8")).get("runs", [])
    if a.since:
        runs = [r for r in runs if r["started_utc"] >= a.since]
    out_dir = os.path.dirname(os.path.abspath(a.index))

    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([c for c, _ in COLUMNS])
        for r in runs:
            w.writerow([_cell(f(r)) for _, f in COLUMNS])

    lines = ["# LangGrasp run summary", ""]
    lines += [f"- **{k}:** {v}" for k, v in headline(runs)]
    lines += ["", "| " + " | ".join(c for c, _ in COLUMNS) + " |",
              "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(_cell(f(r)) for _, f in COLUMNS) + " |" for r in runs]
    lines += ["", "Per-run details: `logs/runs/<run_id>/record.json`; scene image `rgb.png`."]
    open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    for k, v in headline(runs):
        print(f"{k}: {v}")
    print(f"wrote {os.path.join(out_dir, 'summary.md')} and summary.csv ({len(runs)} runs)")


if __name__ == "__main__":
    main()
