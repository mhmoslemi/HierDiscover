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

`configs/sums_diffs.yaml` uses AC2's model, LoRA, optimizer and sampling settings.
It runs 50 steps with up to 12 selected parents and 20 rollouts per parent, a
2,000-state archive, four retained children per parent and short context.
The first step samples 20 rollouts from each of 12 different roots: the pinned
SimpleTES seed and 11 random sets (see "Roots" below).
The RNG setting is `seed: 0`. It fixes the random roots. As in AC2,
`deterministic: false` leaves generation unseeded. Set `deterministic: true` to
activate the configured generation seed.

The task maximizes

```text
C(A) = log(|A+A| / |A|) / log(|A-A| / |A|)
```

for a set of 2–512 distinct integers in `[-1_000_000, 1_000_000]`.
The controller independently computes integer sum/difference cardinalities and
the logarithmic ratio. Valid sets earn `reward = raw_score = C(A)`. Failures
receive zero. The prompt shows `target` and the gap from the selected parent's
score. `target_print` controls record logging. Neither caps the reward.
Both default to the training-free SimpleTES reference, `1.143975`. AlphaEvolve V2's comparison is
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
batch.

## Roots

The pinned seed is the first root only. Every other root (`num_seed_states - 1`
of them) is a random integer set with no program, so its prompt says "No
previous code available" and passes the set as `initial_set`. Sizes are drawn
from 16–128 elements. Densities (size divided by span) are log-spaced from 0.8
for the first random root to 0.02 for the last, which gives spans from about a
hundred to a few thousand. The controller scores each set directly; random sets
score about 0.85–1.0, below the pinned seed.

The sets depend only on the YAML `seed`, so a run's roots are reproducible and
another `seed` gives different ones. The ranges are `RANDOM_SEED_SIZES` and
`RANDOM_SEED_DENSITIES` in `problems/sums_diffs.py`. Roots keep their set
throughout the run, unlike AC2's refreshed random constructions. A resumed run
restores the roots saved in its checkpoint, so earlier runs keep their 12
identical seeds.

Different roots only change where the search starts. Parent selection still
ranks the whole archive by score, so one root's descendants can take over the
later steps.

## Iterative search

The prompt asks for a time-bounded Python search. It shows the measured set,
sumset and difference-set sizes. After the seed step, it shows the selected
parent's editable code and the score before and after that search. Each
candidate receives a fresh `initial_set` list containing the actual integers
that produced the parent's score, even if the parent used a stochastic search.

The model writes `construct_set()` inside the original EVOLVE-BLOCK markers
and returns a flat list of integers. It can call `_compute_c(values)` inside
the function to compare deduplicated candidates. The fixed wrapper provides
`run_code()`, rounds and clamps numeric values, removes duplicates, keeps up to
512 elements and falls back to `[0, 1]` if fewer than two remain. It returns
`(A, claimed_c)`. The independent evaluator checks the returned set and rejects
a claimed-score mismatch greater than `1e-9`.

The preset allows **300 seconds** per evaluation, including startup and the
fixed wrapper. The prompt reflects `sandbox_timeout_s` and the CPU allocation.
Local evaluation uses one CPU per candidate and up to 180 workers. Shared
evaluation uses two CPUs per worker. Nibi and Vulcan routing remain available.

The evaluation deadline applies after generation. To compare prompts, hold
`coder_reasoning_effort` and the rollout count fixed. Compare response lengths
(`n_response_tokens`), the share of short-context responses with a non-null
`injected_token_start` (forced final answer), and valid improvements per minute
using the per-rollout `.meta.json` files and step timings.

## Resume and exports

Start a fresh run for the iterative prompt. The revision check prevents mixing
rollouts from the original SimpleTES prompt with this version.

```sh
sh run-commands/sums_diffs/hinge-b300.sh --resume runs/YOUR_RUN
sh run-commands/sums_diffs/hinge.sh --advantage-mode entropic
sh run-commands/sums_diffs/hinge.sh --advantage-mode hinge2
sh run-commands/sums_diffs/hinge.sh --evaluation-backend shared --shared-eval-socket /path/to/evaluator.sock
```

Normal resume restores the completed checkpoint and restarts unfinished work.
Each completed step and the run root receive
`best_set.json`, `best_set.csv`, `best_score.txt`, and `best_code.py`.
The JSON contains the actual evaluated integers, cardinalities, ratios, and
task revision. The Python export includes the original input set and wrapper.
Use the saved set to reproduce a score because a stochastic optimizer may
return a different set on replay. Standard progress, parent-tree, and
advantage plots are also produced.

Each completed step also refreshes `sums_diffs_solution.pdf` and `.png` in the
run root. The figure draws A, A+A and A−A as circles whose areas are
proportional to their sizes, with the A+A / A−A overlap to scale (A's position
is schematic), and marks the three sets on the number line. To plot any saved
set:

```sh
python -m analysis.plot_sums_diffs runs/YOUR_RUN
python -m analysis.plot_sums_diffs --json runs/YOUR_RUN/best_set.json --out set.pdf
```

Upstream sources are pinned to SimpleTES commit
`47d3413da1d85dc24341219d47452d2601e56a57`. Hashes, the original task text,
seed and AGPL-3.0-or-later license are under `examples/sums_diffs/`.
The active prompt lives in `prompts/task/sums_diffs.py` and uses the same
state formatting as Erdős. The parser reuses the SimpleTES extraction code
vendored for Hadamard.

CPU verification, without model loading:

```sh
python -m pytest -q tests/test_sums_diffs.py
```

The tests compare the evaluator against pinned upstream source and check the
prompt, parent handoff, scoring, checkpointing, exports and CPU placement.
They execute the sandbox, worker bundle and shared worker locally. Full GPU
training and live cluster transport require the deployment environment.
