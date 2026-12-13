#!/bin/sh
set -eu

CDPATH= cd -- "$(dirname -- "$0")/../.."
export TTT_CONFIG="${TTT_CONFIG:-configs/hadamard_explore.yaml}"
exec sh run-commands/hadamard/hinge-b300.sh "$@"
