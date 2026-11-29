#!/bin/sh
set -eu

CDPATH= cd -- "$(dirname -- "$0")/../.."
export AVAILABLE_GPUS=6
export TTT_CONFIG=configs/circle_packing.yaml

exit_status=0
for triout in 2 3; do
    for mode in entropic hinge; do
        printf '\nStarting circle packing triout %s (%s) on GPU %s\n' "$triout" "$mode" "$AVAILABLE_GPUS"
        TRIOUT="$triout" sh ./run.sh --num-steps 4 --advantage-mode "$mode" ||
            exit_status=$?
    done
done
exit "$exit_status"
