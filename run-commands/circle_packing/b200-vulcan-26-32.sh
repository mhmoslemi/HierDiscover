#!/bin/sh
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."

export AVAILABLE_GPUS=5
for circles in 26 32; do
    TRIOUT="$circles" sh run-commands/circle_packing/hinge.sh --num-circles "$circles"
done
