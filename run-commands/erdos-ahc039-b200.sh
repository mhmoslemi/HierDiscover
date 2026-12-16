#!/bin/sh
set -eu

CDPATH= cd -- "$(dirname -- "$0")/.."

# Evaluation CPUs only. Model CPU reservations are separate.
# Match the existing B200_full_ram host headroom instead of the B300 default.
exec "${PYTHON:-python3}" -m runtime.run_b300_suite \
    --tasks erdos,ahc039 --cpu-budget 200 --model-cores-per-run 4 \
    --erdos-gpus 6 --ahc039-gpus 7 --host-reserve-gib 2 "$@"
