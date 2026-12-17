#!/bin/sh
set -eu

CDPATH= cd -- "$(dirname -- "$0")/.."
export AVAILABLE_GPUS=0,1,2,3
export TTT_CONFIG=configs/ac2.yaml
exec sh run-commands/ac2/hinge-b300.sh \
    --resume runs/ac2-hinge-1215-0512-triout101-copy \
    --evaluation-backend local --finish-pending-step "$@"
