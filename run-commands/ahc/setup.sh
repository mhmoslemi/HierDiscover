#!/bin/sh
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."

if [ "$(uname -sm)" != "Linux x86_64" ]; then
    echo "AHC evaluation requires Linux x86_64 (official ALE C++20 image)." >&2
    exit 1
fi
ahc_python="${AHC_EVAL_PYTHON:-../env_cpp/bin/python3}"
if [ ! -x "$ahc_python" ]; then
    if [ "$ahc_python" != "../env_cpp/bin/python3" ]; then
        echo "AHC_EVAL_PYTHON must name an existing environment: $ahc_python" >&2
        exit 1
    fi
    python3.11 -m venv ../env_cpp
fi
if ! "$ahc_python" -m pip --version >/dev/null 2>&1; then
    "$ahc_python" -m ensurepip
fi
"$ahc_python" -m pip install -r requirements/requirements-ahc-eval.txt \
    -c requirements/requirements-ahc.txt
"$ahc_python" -m evaluation.ahc_setup "$@"
"$ahc_python" -m evaluation.ahc_worker --check ahc039
"$ahc_python" -m evaluation.ahc_worker --check ahc058
