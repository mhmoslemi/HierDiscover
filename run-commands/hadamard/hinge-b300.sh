#!/bin/sh
set -eu

CDPATH= cd -- "$(dirname -- "$0")/../.."
export AVAILABLE_GPUS="${AVAILABLE_GPUS:-0,1}"

# Reuse the Hadamard hinge launcher with this machine's profile and checkpoint.
exec sh run-commands/hadamard/hinge.sh \
    --hardware-profile B300_full_ram \
    --coder-model-name /home/mhm/models/gpt-oss-120b "$@"
