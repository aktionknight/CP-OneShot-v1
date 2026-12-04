#!/bin/bash
# Resident ML worker for the LangGrasp UI (models stay loaded on the GPU).
source /mnt/e/wsl_ml/env.sh
export TMPDIR=/tmp
cd /mnt/e/code/Github/CP-OneShot-v1
exec python -m ml_pipeline.ui_bridge --serve 8765
