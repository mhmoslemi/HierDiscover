#!/bin/sh
set -eu

CDPATH= cd -- "$(dirname -- "$0")/.."

# AHC039 on GPUs 0-3 and AHC058 on GPUs 4-7, each from its own YAML
# (configs/ahc039.yaml, configs/ahc058.yaml). Both runs submit candidates to one
# FIFO queue served by EVAL_WORKERS workers. Each worker owns one whole
# physical core (two logical CPUs, upstream's allowance per test case) and
# runs one candidate's 150 cases on it, one after another.
#
# B300-new (2 x Xeon 6776P): 16 of the 128 cores run at 4.6 GHz, the other 112
# at 2.3 GHz under load (measured with a pinned fixed-work loop on every core).
# A timed case must not depend on which worker it lands on, so the 16 fast
# cores go to the two model jobs, 8 each on the socket of their GPUs, and all
# evaluation workers use equal 2.3 GHz cores. 110 of those 112 are workers.
# Set FAST_CORES= (empty) on a host whose cores are all the same speed.
EVAL_WORKERS="${EVAL_WORKERS:-110}"
MODEL_CORES_PER_RUN="${MODEL_CORES_PER_RUN:-8}"
FAST_CORES="${FAST_CORES-0,1,16,17,32,33,48,49,64,65,80,81,96,97,112,113}"

# The queue's broker holds one log file per running candidate.
ulimit -n 65536 2>/dev/null || true

# Optional flags such as --dry-run, --suite-dir, --ahc039-resume RUN_DIR and
# --ahc058-resume RUN_DIR can still be supplied.
exec "${PYTHON:-python3}" -m runtime.run_b300_suite \
    --tasks ahc039,ahc058 --workers "$EVAL_WORKERS" \
    --model-cores-per-run "$MODEL_CORES_PER_RUN" ${FAST_CORES:+--model-core-ids "$FAST_CORES"} \
    --ahc039-gpus 0,1,2,3 --ahc058-gpus 4,5,6,7 "$@"
