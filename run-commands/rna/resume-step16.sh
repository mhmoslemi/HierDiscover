#!/bin/sh
# Finish the saved step without regenerating rollouts, then continue normally.
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."
if [ "$#" -ne 0 ]; then
    echo "Usage: sh run-commands/rna/resume-step16.sh" >&2
    exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export AVAILABLE_GPUS=7
export TTT_CONFIG="$PWD/run-commands/rna/resume-step16.yaml"
rna_resume_run="$PWD/runs/denoising-hinge-1211-0937-triout100-rewind13-3000s"
rna_resume_mode=$(python3 -B - "$rna_resume_run" <<'PY'
from pathlib import Path
import sys
import torch

run = Path(sys.argv[1])
checkpoint = torch.load(run / 'training_state.pt', map_location='cpu', weights_only=False, mmap=True)
step = int(checkpoint['next_step'])
if step < 16:
    raise SystemExit(f'Expected checkpoint at step 16 or later, found {step}')
if step == 16:
    print('--resume-pending-evaluations')
PY
)
if [ -n "$rna_resume_mode" ]; then
    exec sh run-commands/rna/hinge-b300.sh --resume "$rna_resume_run" "$rna_resume_mode"
fi
exec sh run-commands/rna/hinge-b300.sh --resume "$rna_resume_run"
