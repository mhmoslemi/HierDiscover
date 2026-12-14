#!/bin/sh
set -eu

# Change this total shared evaluation worker count (2 CPUs per worker).
EVAL_WORKERS=71

CDPATH= cd -- "$(dirname -- "$0")/.."
exec "${PYTHON:-python3}" -m runtime.run_b300_suite --workers "$EVAL_WORKERS" "$@"
