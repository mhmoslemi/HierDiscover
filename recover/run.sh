#!/bin/sh
set -eu
recover_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$recover_dir/.."
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "${EVAL_PYTHON:-/home/mhm/unsloth_optical/bin/python}" -u "$recover_dir/evaluate.py" "$@"
