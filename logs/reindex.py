#!/usr/bin/env python3
"""Rebuild logs/index.json from every runs/<id>/record.json with the current
run_logger rules (status names, accuracy fields). Records are only re-saved,
never changed otherwise.

    python3 logs/reindex.py
"""
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("LANGGRASP_LOG_DIR", HERE)
spec = importlib.util.spec_from_file_location(
    "run_logger", os.path.join(HERE, "..", "integrations", "langgrasp_ui", "run_logger.py"))
rl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rl)

runs_dir = os.path.join(rl.LOG_ROOT, "runs")
n = 0
for run_id in sorted(os.listdir(runs_dir)):
    path = os.path.join(runs_dir, run_id, "record.json")
    if not os.path.exists(path):
        continue
    with open(path, encoding="utf-8") as fh:
        rec = json.load(fh)
    rec["_dir"] = os.path.join(runs_dir, run_id)
    rl._save(rec)
    n += 1
print(f"re-indexed {n} runs into {os.path.join(rl.LOG_ROOT, 'index.json')}")
