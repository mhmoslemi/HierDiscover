#!/bin/sh
set -eu

# Hinge against entropic on configs/ac2.yaml, seeds 1-3 each: six runs, and
# nothing but the advantage mode and the seed differs between them.
# One GPU (0-5) and one physical core per run; 84 one-core evaluation workers.
# 84 + 6 = this host's 90 physical cores.
#
#   sh run-commands/ac2/ablation-b300.sh --dry-run     # print the plan, start nothing
#   sh run-commands/ac2/ablation-b300.sh
CDPATH= cd -- "$(dirname -- "$0")/../.."
exec "${PYTHON:-python3}" -m runtime.run_seed_suite \
    --config configs/ac2.yaml \
    --runs "${RUNS:-hinge:1,hinge:2,hinge:3,entropic:1,entropic:2,entropic:3}" \
    --workers 84 "$@"
