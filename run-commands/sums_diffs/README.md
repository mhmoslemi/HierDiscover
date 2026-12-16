# Sum–Difference with hinge

From this checkout on the Linux GPU training host:

```sh
AVAILABLE_GPUS=0,1 sh run-commands/sums_diffs/hinge.sh
```

For the existing B300 environment:

```sh
sh run-commands/sums_diffs/hinge-b300.sh
```

The B300 launcher defaults to GPUs `0,1,2,3`, the `B300_full_ram` profile,
and `/home/mhm/models/gpt-oss-120b`, matching the AC2 launcher. Override
`AVAILABLE_GPUS` or pass CLI options after the script name. The ordinary
launcher defaults to GPUs `6,7`. `TRIOUT=0` is only a run-directory label.

`configs/sums_diffs.yaml` copies AC2's model, LoRA, optimizer, search, and sampling
settings: 50 steps, up to 12 selected parents and 36 rollouts per parent, a
2,000-state archive, four retained children per parent, and short context.
It uses 12 independent seed roots so the first step has all 432 rollouts.
The RNG setting is `seed: 0`; as in AC2, `deterministic: false` leaves generation
unseeded. Set `deterministic: true` to activate the configured generation seed.

The task maximizes

```text
C(A) = log(|A+A| / |A|) / log(|A-A| / |A|)
```

for a set of 2–512 distinct integers in `[-1_000_000, 1_000_000]`.
The controller independently computes integer sum/difference cardinalities and
the logarithmic ratio. `reward = raw_score = C(A)` for valid sets; failures
receive zero. `target` and `target_print` are comparison thresholds, not reward
caps or additions to the upstream prompt. The preset uses the requested
training-free SimpleTES reference, `1.143975`; AlphaEvolve V2's comparison is
`1.121936`. The later released post-training construction, scoring
`1.1448868597133133`, is an offline test fixture only.

The pinned initial program returns

```text
[0, 1, 2, 4, 5, 9, 12, 13, 14, 16, 17, 21, 24, 25, 26, 28, 29]
```

Its measured counts are `|A|=17`, `|A+A|=59`, and `|A-A|=55`, giving
`C(A)=1.0597930945472454`. Initialization evaluates the unchanged program 16
times and keeps the maximum, matching SimpleTES. This particular seed is
deterministic. Archive roots have timestep `-1`; step `0` is the first generated
batch. Roots retain the same seed throughout the run, unlike AC2's refreshed
random constructions.

Each prompt uses SimpleTES's standard generation/inspiration templates with one
selected parent and its measured metrics. The model evolves `construct_set()`
inside the original markers. The original fixed suffix reconstructs `run_code()`
and sanitizes the construction: round numeric values, clamp bounds, deduplicate,
keep at most 512 elements, and fall back to `[0, 1]` if fewer than two remain.
The independent evaluator then checks the returned set and any claimed score.
It rejects a claimed-score mismatch greater than `1e-9`, as the upstream code
does. The upstream tuple/list result-container convention is preserved; the
fixed wrapper returns `(A, claimed_c)`.

No construction is injected as `GLOBAL_BEST_CONSTRUCTION`. The parent program
and metrics provide iterative feedback; your PUCT/UCT selection and
entropic/hinge/hinge2 updates control search and training. Metrics survive
archive checkpoints, and duplicate canonical sets are not re-admitted.

Evaluation uses a **180-second hard deadline**, including program startup and
the fixed wrapper. Changing `sandbox_timeout_s` updates both execution and the
prompt. The default is local evaluation with two CPUs per candidate and up to
70 workers, using the existing CPU placement policy. No evaluation GPU or
external dataset is needed. Nibi/Vulcan routing and the shared evaluator are
supported through the existing configuration/CLI. This task is not added to
the combined B300 suite's default job/GPU assignments.

```sh
sh run-commands/sums_diffs/hinge-b300.sh --resume runs/YOUR_RUN
sh run-commands/sums_diffs/hinge.sh --advantage-mode entropic
sh run-commands/sums_diffs/hinge.sh --advantage-mode hinge2
sh run-commands/sums_diffs/hinge.sh --evaluation-backend shared --shared-eval-socket /path/to/evaluator.sock
```

Normal resume restores the completed checkpoint and restarts unfinished work.
Prompt/evaluator revisions must match; supported launch overrides follow the
existing resume rules. Each completed step and the run root receive
`best_set.json`, `best_set.csv`, `best_score.txt`, and `best_code.py`.
The JSON contains the actual evaluated integers, cardinalities, ratios, and
task revision. Use this saved set to reproduce a score: rerunning a stochastic
optimizer may return a different set. Standard progress, parent-tree, and
advantage plots are also produced.

Upstream sources are pinned to SimpleTES commit
`47d3413da1d85dc24341219d47452d2601e56a57`; hashes and AGPL-3.0-or-later licensing
are under `examples/sums_diffs/`. The generic upstream template/extraction
modules already vendored for Hadamard are reused. Dependency-list prompt text
is omitted, as in that integration, rather than promising upstream's optional
commercial solvers in the local environment.

CPU verification, without model loading:

```sh
python -m pytest -q tests/test_sums_diffs.py
```

The tests compare the evaluator and complete parent prompts against pinned
upstream source, execute real sandbox/remote-bundle/shared-worker candidates,
and exercise iteration, checkpointing, exports, and CPU placement. Full GPU
training and live cluster transport require the deployment environment.
