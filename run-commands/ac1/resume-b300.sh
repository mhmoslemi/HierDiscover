#!/bin/sh
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."
exec sh run-commands/ac1/hinge-b300.sh \
    --resume runs/ac1-hinge-1207-0711-triout100 \
    --finish-pending-step --evaluation-backend nibi --eval-cpus 2 --nibi-memory-mb 20480 "$@"
