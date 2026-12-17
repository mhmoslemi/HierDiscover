#!/bin/sh
set -eu

CDPATH= cd -- "$(dirname -- "$0")/.."
export AVAILABLE_GPUS=6,7
export TTT_CONFIG=configs/ahc058.yaml
exec sh run-commands/ahc058/hinge.sh \
    --resume runs/ahc058-hinge-1217-0849-triout106 \
    --evaluation-backend local --finish-pending-step "$@"
