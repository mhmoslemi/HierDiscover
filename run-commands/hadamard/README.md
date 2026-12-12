# Hadamard-29 with hinge

Run from this checkout on the existing Linux GPU training environment:

```sh
AVAILABLE_GPUS=0,1 sh run-commands/hadamard/hinge.sh
```

For B300, the profile and local model path are preset:

```sh
sh run-commands/hadamard/hinge-b300.sh
```

This defaults to GPUs `0,1`, `B300_full_ram`, and
`/home/mhm/models/gpt-oss-120b`. Override the GPU selection with
`AVAILABLE_GPUS=4,5 sh run-commands/hadamard/hinge-b300.sh`.
Additional CLI arguments are forwarded to the existing hinge launcher.

Choose free GPUs on your machine. The launcher uses `configs/hadamard.yaml`,
GPT-OSS-120B, and the existing `hinge` objective. It supports the usual CLI
overrides, for example `--hardware-profile B300_full_ram`,
`--coder-model-name /path/to/gpt-oss-120b`, `--groups-per-step 8`,
`--group-size 24`, and `--num-steps 100`. Resume a Hadamard run with
`--resume runs/hadamard-hinge-...`.

The preset runs 100 steps with 8 parents and 24 children per parent (192
candidates per step), short context enabled, and reset disabled as in AC2.
The launcher selects hinge, following the AC launch convention.

Evaluation defaults to **local CPUs**, with two threads per candidate, up to
60 concurrent workers, and a 350-second hard deadline. Worker count is set by
`local_eval_workers` in the Hadamard YAML. No dedicated evaluation GPU or
external dataset is needed. The existing Nibi/Vulcan evaluation configuration is also
supported if you explicitly select those workers. Memory admission follows
HierDiscover's existing runtime, not SimpleTES's host-RAM/concurrency formula.

The task maximizes `abs(det(H))` for a 29-by-29 matrix whose entries are exactly
`+1` or `-1`. An independent integer Bareiss calculation supplies both the
reported metric and training reward:

```text
reward = abs(det(H)) / 1270698346568170340352
```

Invalid candidates receive zero. A valid singular matrix has zero reward and
remains valid. The reference `160/171 = 0.935672514619883...` is not a reward cap.
The denominator follows SimpleTES's evaluator; its README's `29**(29/2)` formula
would produce a different metric.

The pinned upstream seed is evaluated at startup and copied into independent
archive roots. Its measured score is `0.14327485380116958`; no seed score is
assumed by the implementation. Generation uses HierDiscover's parent feedback
and preserves the upstream `EVOLVE-BLOCK` boundaries and `run_code()` wrapper.
There is no injected `GLOBAL_BEST_CONSTRUCTION` warm start. This runs Hadamard
with the project's hinge method; it does not reproduce the SimpleTES or
HarnessTTT search algorithms.

Each completed step and the run root contain `best_matrix.json`,
`best_matrix.csv`, `best_score.txt`, and `best_code.py`. The JSON stores the exact
determinant as a decimal string. All 841 matrix entries also survive archive
checkpoints and rollout replay. Use the saved matrix to reproduce a score;
rerunning an evolved optimizer can produce another matrix.

The seed, original task text, source hashes, and upstream AGPL-3.0-or-later
license are in `examples/hadamard/`. The published matrix under
`tests/fixtures/` is exclusively a verification fixture and is never a seed.

CPU verification (in an environment with the project's test dependencies):

```sh
python -m pytest tests/test_hadamard.py
```
