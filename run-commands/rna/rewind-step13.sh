#!/bin/sh
# Create the one-time branch, then resume it with the normal B300 launcher.
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."
if [ "$#" -ne 0 ]; then
    echo "Usage: sh run-commands/rna/rewind-step13.sh" >&2
    exit 2
fi
rna_rewind_source="$PWD/runs/denoising-hinge-1211-0937-triout100"
rna_rewind_destination="${rna_rewind_source}-rewind13-3000s"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python3 run-commands/rna/rewind-step13.py \
    --source "$rna_rewind_source" --destination "$rna_rewind_destination"
export TTT_CONFIG="$rna_rewind_destination/rewind-launch.yaml"
exec sh run-commands/rna/hinge-b300.sh --resume "$rna_rewind_destination"
