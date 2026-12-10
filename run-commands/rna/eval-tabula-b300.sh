#!/bin/sh
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."
eval_python="${EVAL_PYTHON:-/home/mhm/unsloth_optical/bin/python}"
export CUDA_VISIBLE_DEVICES=""
export OPENPROBLEMS_CACHE_DIR="${OPENPROBLEMS_CACHE_DIR:-/home/mhm/software/optical-denoising/data/openproblems_cache}"
export PYTHONFAULTHANDLER=1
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
    printf '\n%s output:\n' "$method"
    tail -n 50 "$output/$method/evaluation.log"
done
exit "$status"
