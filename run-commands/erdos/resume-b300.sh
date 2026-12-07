#!/bin/sh
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."
exec sh run-commands/erdos/hinge-b300.sh \
    --resume runs/erdos-hinge-1207-0711-triout100 --finish-pending-step "$@"
