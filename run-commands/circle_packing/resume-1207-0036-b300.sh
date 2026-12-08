#!/bin/sh
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."
export AVAILABLE_GPUS=0,1,2,3
export TTT_CONFIG=configs/circle_packing.yaml

# 50 evaluation CPUs plus inference cores, on separate CPU sets for each run.
exec taskset -c 0-59 sh run-commands/circle_packing/hinge.sh \
    --resume runs/circle_packing-hinge-1207-0036-triout32 \
    --hardware-profile B300_full_ram --coder-model-name /home/mhm/models/gpt-oss-120b \
    --evaluation-backend local --local-eval-workers 50 \
    --num-steps 12 --groups-per-step 8 --group-size 22 "$@"
