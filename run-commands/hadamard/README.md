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

For the **Hadamard-only exploration experiment**, start a fresh run with:

```sh
sh run-commands/hadamard/hinge-explore-b300.sh
```

This selects `configs/hadamard_explore.yaml`, which matches the original preset
except for `hadamard_failure_feedback: true` and `hadamard_diverse_parents: 2`.
The original `hinge-b300.sh` and `configs/hadamard.yaml` retain baseline behavior.
The experiment keeps the same task text, initial seed, scoring, hinge loss, 100
steps, 8 parents, 24 children, 60 workers, 2 CPUs per evaluation, and 500-second limit.

After initialization, six parents follow the existing PUCT selection. Two slots
prefer unseen absolute row/column Gram-matrix histograms, then unrelated branches,
fewer previous expansions, and higher scores. The histograms are a cheap
structural proxy, not a full matrix-equivalence test. Exploration slots may select
ancestors blocked by the normal picker, allowing earlier branches to be revisited.
Initialization still selects the original eight seed roots without diversification.

The upstream failure-pattern section receives the five most frequent errors from
the previous four completed steps, with frequencies measured over all trials.
Feedback is empty at step 0. The input window and counts are saved in each
`stepNN/stepNN.hadamard-feedback.json`; selection roles and structural-novelty flags
are saved in parent selections and rollout metadata. Feedback snapshots are reused
on interrupted-step resume. Prompt revisions identify both experimental options.

Resume this experiment with the same launcher plus `--resume runs/hadamard-hinge-...`.
Switching an existing baseline run to the experimental settings is rejected so
the comparison starts from the same original seed. The experiment changes both
feedback and selection together; its results alone cannot attribute a gain to
one of those changes. No other benchmark accepts these two configuration keys.

Choose free GPUs on your machine. The launcher uses `configs/hadamard.yaml`,
GPT-OSS-120B, and the existing `hinge` objective. It supports the usual CLI
overrides, for example `--hardware-profile B300_full_ram`,
`--coder-model-name /path/to/gpt-oss-120b`, `--groups-per-step 8`,
`--group-size 24`, and `--num-steps 100`. Resume a Hadamard run with
`--resume runs/hadamard-hinge-...`.

The preset runs 100 steps with 8 parents and 24 children per parent (192
candidates per step), short context enabled, and reset enabled.
The launcher selects hinge, following the AC launch convention.

Evaluation defaults to **local CPUs**, with two threads per candidate, up to
60 concurrent workers, and a 500-second hard deadline. Worker count is set by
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

The unchanged pinned upstream seed is evaluated **16 times**, keeping the highest
valid score, matching SimpleTES's default initialization. Local concurrency is
bounded by available CPUs. The selected result is copied into eight independent
hinge archive roots, all with the same original source, matrix, score, and metrics.
Its measured score is `0.14327485380116958`; no seed score is assumed. These roots
have timestep `-1`; step `0` is the first 192 generated candidates before training.

Generation uses the **unmodified SimpleTES standard generation and inspiration
templates** (its default `balance` renderer, also used by non-`rpucg` selectors).
The hinge-selected parent fills one inspiration slot. Its measured determinant
ratio, absolute determinant, validity, evaluation duration, and combined score
use upstream's formatting. These metrics survive archive checkpoints. There is
no custom target/gap text, evaluation-contract paragraph, or strategy instruction.
The configured deadline is the sole task-text substitution: the current preset
says 500 seconds; setting `sandbox_timeout_s: 350` preserves the original task
text verbatim. Evaluation duration comes from this project's execution wrapper.

The original seed source and upstream marker extraction/fixed-wrapper code are
preserved. No `GLOBAL_BEST_CONSTRUCTION` is injected (upstream defaults to off).
Hinge still controls parent selection, training, sampling, and the number of
children; it does not reproduce SimpleTES's multi-inspiration search, reflection,
or failure-history policies. Other baselines are unchanged.

The new prompt revision ends in `hadamard29-upstream-prompt-v2`. Use a fresh run
to compare from the unchanged seed; resuming an old run retains its already
trained adapter and archive. Old archives lacking evaluator metrics can recover
determinant metrics from saved matrices, but cannot recover an unrecorded duration.

Each completed step and the run root contain `best_matrix.json`,
`best_matrix.csv`, `best_score.txt`, and `best_code.py`. The JSON stores the exact
determinant as a decimal string. All 841 matrix entries also survive archive
checkpoints and rollout replay. Use the saved matrix to reproduce a score;
rerunning an evolved optimizer can produce another matrix.

The seed, original task text, source hashes, upstream prompt-builder test oracle,
and upstream AGPL-3.0-or-later license are in `examples/hadamard/`. Vendored
template and extraction modules are under `prompts/task/hadamard_simpletes_*`.
Tests compare complete rendered initial and later-parent prompts with the pinned
upstream renderer, holding its runtime inputs equal. The published matrix under
`tests/fixtures/` is exclusively a verification fixture and is never a seed.

CPU verification (in an environment with the project's test dependencies):

```sh
python -m pytest tests/test_hadamard.py
```
