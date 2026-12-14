#!/bin/sh
set -eu

CDPATH= cd -- "$(dirname -- "$0")/.."
exec "${PYTHON:-python3}" -m runtime.run_b300_suite "$@"
