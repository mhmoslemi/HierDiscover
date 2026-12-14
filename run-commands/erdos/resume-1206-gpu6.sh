#!/bin/sh
# Fixed endpoint: retries do not add another ten steps.
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."
if [ "$#" -ne 0 ]; then
    echo "Usage: sh run-commands/erdos/resume-1206-gpu6.sh" >&2
    exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export AVAILABLE_GPUS=6
export TTT_CONFIG="$PWD/run-commands/erdos/resume-1206-gpu6.yaml"
erdos_recovered_run="$PWD/runs/erdos-hinge-1206-1426-triout100-resume10"
python3 run-commands/erdos/check-resume10.py --prepare \
    "$PWD/runs/erdos-hinge-1206-1426-triout100" \
    "$PWD/.audit/erdos-step09-b200-20261213/complete" \
    "$erdos_recovered_run"
exec sh run-commands/erdos/hinge-b300.sh \
    --resume "$erdos_recovered_run" \
    --num-steps 20 --evaluation-backend local
