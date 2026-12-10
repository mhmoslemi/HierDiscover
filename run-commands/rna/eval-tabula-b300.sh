#!/bin/sh
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."
eval_python="${EVAL_PYTHON:-/home/mhm/unsloth_optical/bin/python}"
export CPUS_PER_JOB="${CPUS_PER_JOB:-8}"
export CUDA_VISIBLE_DEVICES=""
export OPENPROBLEMS_CACHE_DIR="${OPENPROBLEMS_CACHE_DIR:-/home/mhm/software/optical-denoising/data/openproblems_cache}"
export OMP_NUM_THREADS="$CPUS_PER_JOB" OPENBLAS_NUM_THREADS="$CPUS_PER_JOB"
export MKL_NUM_THREADS="$CPUS_PER_JOB" NUMEXPR_NUM_THREADS="$CPUS_PER_JOB" NUMBA_NUM_THREADS="$CPUS_PER_JOB"
command -v taskset >/dev/null
cpu_pairs=$("$eval_python" - <<'PY'
import os
n = int(os.environ['CPUS_PER_JOB'])
available = sorted(os.sched_getaffinity(0))
if n < 1 or len(available) < 2*n:
    raise SystemExit(f'Need {2*n} allowed CPUs for two jobs; available: {len(available)}')
for start in (0, n):
    print(','.join(map(str, available[start:start+n])))
PY
)
set -- $cpu_pairs
ttt_cpus=$1
simpletes_cpus=$2
# Prepare shared data once, before starting either evaluator.
"$eval_python" -m evaluation.denoising_reporting --prepare
mkdir -p .runtime
output=$(mktemp -d "$PWD/.runtime/tabula-baselines-XXXXXXXX")
mkdir -p "$output/ttt" "$output/simpletes"
printf 'Results: %s\nTTT CPUs: %s\nSimpleTES CPUs: %s\n' "$output" "$ttt_cpus" "$simpletes_cpus"
taskset -c "$ttt_cpus" "$eval_python" -u run-commands/rna/eval-tabula.py ttt "$output/ttt" \
    --cpus "$CPUS_PER_JOB" --timeout "${TIMEOUT_S:-7200}" > "$output/ttt/evaluation.log" 2>&1 &
ttt_pid=$!
taskset -c "$simpletes_cpus" "$eval_python" -u run-commands/rna/eval-tabula.py simpletes "$output/simpletes" \
    --cpus "$CPUS_PER_JOB" --timeout "${TIMEOUT_S:-7200}" > "$output/simpletes/evaluation.log" 2>&1 &
simpletes_pid=$!
status=0
wait "$ttt_pid" || status=1
wait "$simpletes_pid" || status=1
for method in ttt simpletes; do
    printf '\n%s results:\n' "$method"
    if [ -f "$output/$method/metrics.json" ]; then
        cat "$output/$method/metrics.json"
    else
        cat "$output/$method/evaluation.log"
    fi
done
exit "$status"
