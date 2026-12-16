#!/bin/sh
set -eu

CDPATH= cd -- "$(dirname -- "$0")/../.."
export AVAILABLE_GPUS="${AVAILABLE_GPUS:-0,1,2,3}"
export TTT_CONFIG="${TTT_CONFIG:-$PWD/configs/ac2.yaml}"
export PYTHONDONTWRITEBYTECODE=1
ac2_resume_run="$PWD/runs/ac2-hinge-1215-0512-triout101-copy2"

case "${1:-}" in
    --check)
        exec python3 -B run-commands/ac2/rewind-step10.py --check "$ac2_resume_run"
        ;;
    --prepare-only)
        exec python3 -B run-commands/ac2/rewind-step10.py "$ac2_resume_run"
        ;;
esac

python3 -B run-commands/ac2/rewind-step10.py "$ac2_resume_run"
exec sh run-commands/ac2/hinge-b300.sh \
    --resume "$ac2_resume_run" --evaluation-backend local "$@"
