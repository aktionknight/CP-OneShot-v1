#!/usr/bin/env python3
"""Language-guided grasp from the CP-OneShot-v1 ML pipeline -> targets.json.

    python3 -I ml_semantic_grasp.py --scene work/scene --out work/targets.json
            --instruction "<typed in the UI>"

Runs ml_pipeline.ui_bridge from the ML repo in its own venv on E: (Gemini
parse -> Grounding DINO -> SAM 2 -> side-grasp sampler -> CLIP part scoring).
The bridge writes grasp (open) -> close -> lift waypoints with object_width_m
and object.top_z_base. position_base is the object-axis centre at fingertip
height; this server adds the fixed-jaw offset, hovers above the object and
descends straight down. Nothing moves until you press Execute.

Loading the models from E: takes ~3 min, longer than the server's 180 s
script limit, so start the resident worker once per session first:

    source /mnt/e/wsl_ml/env.sh && cd /mnt/e/code/Github/CP-OneShot-v1 \
        && python -m ml_pipeline.ui_bridge --serve 8765

This script sends each request to that worker. If no worker is running it
falls back to a one-off process (which may time out on a cold start).
Model weights and caches stay on E: (/mnt/e/wsl_ml); execution stays in WSL.
Without --target, the instruction is parsed by Gemini (key in the repo's .env).
"""
import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

INSTRUCTION = None         # comes from the UI instruction box, passed through unchanged
TARGET = None               # e.g. "red can" to skip Gemini parsing
TARGET_PART = None          # e.g. "handle"
AVOID_PART = None           # e.g. "blade"

ML_REPO = "/mnt/e/code/Github/CP-OneShot-v1"
ML_ROOT = "/mnt/e/wsl_ml"
ML_PYTHON = os.environ.get("ML_PYTHON", f"{ML_ROOT}/venvs/langgrasp/bin/python")
ML_TIMEOUT_S = 170          # the server kills scripts at 180 s
WORKER = "http://127.0.0.1:8765/"
DRIFT_GUARD = os.path.expanduser("~/lg_inv/camera_drift_guard.py")


def check_camera(rgb_path):
    """Refuse to write targets if the camera moved since the hand-eye calibration."""
    if not os.path.exists(DRIFT_GUARD):
        print(f"WARNING: no camera drift guard at {DRIFT_GUARD}; camera position not checked")
        return
    r = subprocess.run([sys.executable, DRIFT_GUARD, "check", rgb_path],
                       capture_output=True, text=True, timeout=60)
    for line in (r.stdout + r.stderr).splitlines():
        if line.strip():
            print(f"[camera] {line}")
    if r.returncode == 1:
        sys.exit("camera moved since the hand-eye calibration; re-calibrate before picking")
    if r.returncode != 0:
        print("WARNING: camera drift guard could not tell whether the camera moved")


def ask_worker(request):
    """True if the worker handled the request; False if no worker is listening."""
    try:
        req = urllib.request.Request(WORKER, json.dumps(request).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=ML_TIMEOUT_S) as resp:
            reply = json.load(resp)
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, ConnectionRefusedError):
            return False
        sys.exit(f"ML worker failed: {exc.reason}")
    except TimeoutError:
        sys.exit(f"ML worker did not answer within {ML_TIMEOUT_S} s (still loading models?)")
    print(f"ML worker: {request['instruction']!r}")
    for line in reply["log"]:
        print(line)
    if not reply["ok"]:
        sys.exit("ML pipeline wrote no targets")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--instruction", default=INSTRUCTION)
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--part", default=TARGET_PART)
    ap.add_argument("--avoid", default=AVOID_PART)
    a = ap.parse_args()
    if not (a.instruction or "").strip():
        sys.exit("type an instruction in the UI box above the script, then Capture & Run")
    check_camera(os.path.join(a.scene, "rgb.png"))

    out = os.path.abspath(a.out)
    request = {"scene": os.path.abspath(a.scene), "out": out, "instruction": a.instruction,
               "ml_json": os.path.join(os.path.dirname(out), "ml_result.json"),
               "target": a.target, "part": a.part, "avoid": a.avoid}
    if ask_worker(request):
        return
    print(f"no ML worker at {WORKER}; running a one-off process (slow cold start)")
    cmd = [ML_PYTHON, "-m", "ml_pipeline.ui_bridge", "--scene", request["scene"],
           "--out", out, "--instruction", a.instruction, "--ml-json", request["ml_json"]]
    for flag, value in (("--target", a.target), ("--part", a.part), ("--avoid", a.avoid)):
        if value:
            cmd += [flag, value]
    env = dict(os.environ,
               PIP_CACHE_DIR=f"{ML_ROOT}/cache/pip", HF_HOME=f"{ML_ROOT}/cache/hf",
               TORCH_HOME=f"{ML_ROOT}/cache/torch", XDG_CACHE_HOME=f"{ML_ROOT}/cache/xdg",
               HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    sys.stdout.flush()
    proc = subprocess.run(cmd, cwd=ML_REPO, env=env, timeout=ML_TIMEOUT_S)
    if proc.returncode != 0:
        sys.exit(f"ML pipeline wrote no targets (exit {proc.returncode})")


if __name__ == "__main__":
    main()
