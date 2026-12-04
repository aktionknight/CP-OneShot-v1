#!/usr/bin/env python3
"""Test helper: same as pick_can.py but stops at the grasp point with the
jaws OPEN (no close, no lift), so the jaw placement can be inspected."""
import json, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
r = subprocess.run([sys.executable, "-I", os.path.join(here, "pick_can.py")] + sys.argv[1:])
if r.returncode:
    sys.exit(r.returncode)
out = sys.argv[sys.argv.index("--out") + 1]
t = json.load(open(out))
t["targets"] = [w for w in t["targets"] if w["name"] == "grasp"]
json.dump(t, open(out, "w"), indent=1)
print("descend-only: kept the grasp waypoint, jaws stay open")
