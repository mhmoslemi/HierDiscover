#!/bin/sh
set -eu

# Total budget: 56 shared AC1/AC2 workers + 15 private RNA workers.
# Reserve two logical CPUs per worker; RNA keeps eval_cpus=1.
EVAL_WORKERS=71
RNA_WORKERS=15

CDPATH= cd -- "$(dirname -- "$0")/.."
rna_resume_run="${RNA_RESUME_RUN:-$PWD/runs/denoising-hinge-1211-0937-triout100}"

# Use the live task YAML files and the RNA checkpoint's next_step. No pending
# batch recovery flags: the previous RNA step has already finished.
exec "${PYTHON:-python3}" -m runtime.run_b300_suite \
    --tasks ac1,ac2,rna --workers "$EVAL_WORKERS" --rna-workers "$RNA_WORKERS" \
    --rna-resume "$rna_resume_run" "$@"
