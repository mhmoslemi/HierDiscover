#!/bin/sh
set -eu

CDPATH= cd -- "$(dirname -- "$0")/.."
exec sh run-commands/erdos-ahc058-b200.sh \
    --ram-plan-mode runtime --offload-budget-gib 64 \
    --erdos-resume runs/erdos-hinge-1217-0849-triout104 \
    --ahc058-resume runs/ahc058-hinge-1217-0849-triout106 "$@"
