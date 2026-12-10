#!/bin/sh
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."
eval_python="${EVAL_PYTHON:-/home/mhm/unsloth_optical/bin/python}"
export CUDA_VISIBLE_DEVICES=""
export OPENPROBLEMS_CACHE_DIR="${OPENPROBLEMS_CACHE_DIR:-/home/mhm/software/optical-denoising/data/openproblems_cache}"
# Prepare shared data once, before starting either evaluator.
"$eval_python" -m evaluation.denoising_reporting --prepare
mkdir -p .runtime
output=$(mktemp -d "$PWD/.runtime/tabula-baselines-XXXXXXXX")
mkdir -p "$output/ttt" "$output/simpletes"
printf 'Results: %s\n' "$output"
"$eval_python" -u run-commands/rna/eval-tabula.py ttt "$output/ttt" > "$output/ttt/evaluation.log" 2>&1 &
ttt_pid=$!
"$eval_python" -u run-commands/rna/eval-tabula.py simpletes "$output/simpletes" > "$output/simpletes/evaluation.log" 2>&1 &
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
