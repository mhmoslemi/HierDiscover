#!/usr/bin/env bash
# Run with the AC1 trainer stopped. Only signals this project's Nibi workers.
set -euo pipefail

ssh -T -o BatchMode=yes -o ConnectTimeout=10 "${NIBI_HOST:-Nibi}" bash -s <<'REMOTE'
set -euo pipefail
cleanup=$(cat <<'PY'
import os
import re
import signal
import sys
import time
from pathlib import Path

job = sys.argv[1]

def matches(proc):
    try:
        if proc.stat().st_uid != os.getuid():
            return False
        args = (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
        if len(args) != 6 or args[1:4] != [b"-m", b"evaluation.nibi_worker", b"worker"]:
            return False
        root = Path(os.fsdecode(args[4]))
        return (args[5] == job.encode()
                and root.parent.name == "runs"
                and root.parent.parent.name == "hierdiscover-evaluation"
                and re.fullmatch(r"[0-9a-f]{32}", root.name) is not None)
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return False

workers = [p for p in Path("/proc").glob("[0-9]*") if matches(p)]
print(f"Allocation {job}: stopping {len(workers)} Nibi worker processes", flush=True)
for sig in (signal.SIGTERM, signal.SIGKILL):
    for proc in workers:
        if matches(proc):
            try:
                os.kill(int(proc.name), sig)
            except ProcessLookupError:
                pass
    for _ in range(20):
        if not any(matches(p) for p in workers):
            break
        time.sleep(0.25)
    else:
        continue
    break
if any(matches(p) for p in workers):
    sys.exit(f"Allocation {job}: some workers did not stop")
PY
)

for job in 29403095 29403362 29404936 29407145 29409056 29409057 29409241; do
    srun --jobid="$job" --overlap --exact --nodes=1 --ntasks=1 \
        --cpus-per-task=1 --mem=128M --cpu-bind=none --immediate=15 \
        python3 -c "$cleanup" "$job"
done
echo "Nibi worker cleanup finished. CPU allocations kept."
REMOTE
