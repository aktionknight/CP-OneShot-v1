#!/bin/bash
# Restart the LangGrasp UI server (localhost:8080) and make sure the ML worker runs.
# Only run this with the arm at rest.
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
cd ~/langgrasp_ui || exit 1
# Refuse while the arm is executing (busy covers run, execute and home).
if [[ " $* " != *" --force "* ]] && curl -s -m 3 localhost:8080/api/status | python3 -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("busy") else 1)' 2>/dev/null; then
    echo "server is busy (Execute or Run in progress); not restarting. Try again when it finishes."
    exit 1
fi
# --ml: also restart the ML worker so changes to ml_pipeline/ load (cold load ~2.5 min)
if [[ " $* " == *" --ml "* ]]; then
    pkill -f "ml_pipeline.ui_bridge --serve" && sleep 2
fi
pkill -f "^python3 server.py" && sleep 2
pkill -9 -f "^python3 server.py" && sleep 1   # it can ignore SIGTERM while holding :8080
setsid nohup python3 server.py > server.log 2>&1 < /dev/null &
if ! pgrep -f "[m]l_pipeline.ui_bridge --serve" > /dev/null; then
    setsid nohup /mnt/e/wsl_ml/start_worker.sh > /mnt/e/wsl_ml/worker.log 2>&1 < /dev/null &
fi
sleep 10
curl -s -m 5 localhost:8080/api/status | python3 -c 'import json,sys; s=json.load(sys.stdin); print("server up:", {k: s[k] for k in ("ros", "camera", "arm_connected", "calibrated")})' \
    || echo "server did not answer; see ~/langgrasp_ui/server.log"
