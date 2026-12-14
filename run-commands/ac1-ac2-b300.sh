#!/bin/sh
set -eu

CDPATH= cd -- "$(dirname -- "$0")/.."

# RNA evaluates on logical CPUs 0-29 in its separately launched process.
# Give the existing suite only the remaining allowed CPUs. It reserves its
# model cores as usual, then assigns 112 CPUs to one shared 56-worker queue.
ac_cpu_ids=$("${PYTHON:-python3}" - <<'PY'
import os

if not hasattr(os, "sched_getaffinity"):
    raise SystemExit("This launcher requires Linux CPU affinity support")
cpus = sorted(cpu for cpu in os.sched_getaffinity(0) if cpu >= 30)
if len(cpus) < 112:
    raise SystemExit(
        f"Need 112 evaluation CPUs outside 0-29, plus model cores; only {len(cpus)} CPUs are allowed")
print(",".join(map(str, cpus)))
PY
)

# Keep this launch AC-only with the agreed resources. Optional flags such as
# --dry-run, --suite-dir, and --ac1-resume/--ac2-resume can still be supplied.
exec "${PYTHON:-python3}" -m runtime.run_b300_suite "$@" \
    --tasks ac1,ac2 --workers 56 --cpu-ids "$ac_cpu_ids" \
    --ac1-gpus 0,1 --ac2-gpus 2,3
