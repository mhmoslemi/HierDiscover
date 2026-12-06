#!/bin/sh
set -eu
CDPATH= cd -- "$(dirname -- "$0")/.."
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
exec python3 recovery_memory/recover.py "$@"
