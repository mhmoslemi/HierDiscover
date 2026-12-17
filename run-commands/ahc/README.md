# AHC039 and AHC058

These are two separate discovery tasks. Both presets use the shared YAML
settings from `configs/ac2.yaml` for training, generation, search, and workers.
The AHC settings can be changed independently in each YAML.
Their evaluator interpreter is `../env_cpp/bin/python3`, relative to this checkout.

## Prepare the evaluator

Run on **Linux x86_64**, with the toolchain from
[`yimjk/ale-bench:cpp20-202301`](https://github.com/test-time-training/discover/blob/6c40e82dab9d5de7416ac873ad5cd3106084aaed/examples/ahc/setup.md).
Use an outer container or an equivalently provisioned evaluation host. A Python
venv alone does not provide GCC, C++ libraries, GNU time, or process isolation.
No evaluation GPU is needed.

From the repository root:

```sh
bash run-commands/ahc/setup.sh
```

This creates the sibling Python 3.11 environment if absent, installs only the
evaluator dependency subset under the upstream constraints, downloads the
official cache with TLS verification, verifies its pinned SHA-256, extracts four
allowlisted assets, materializes the 150 individual input files per problem
byte-for-byte from the verified JSON inputs, and checks both problems and the
C++ toolchain. Preflight verifies every individual input file as well as the
original assets.
`ALE_BENCH_CACHE` overrides `.runtime/ahc/cache`. An already downloaded archive
can be supplied with `--archive /path/to/cache.zip`.

To repair missing or corrupted individual input files from an existing verified
cache without downloading it again:

```sh
../env_cpp/bin/python3 -m evaluation.ahc_setup --cached
```

The image/host must provide `g++-12`, `/usr/bin/time`, `timeout`, `prlimit`,
GMP, Eigen, Boost, and `/opt/ac-library`. Setup checks these; it does not install
system packages or modify the model environment. The bundled tester binaries
are Linux x86_64 binaries, so native macOS evaluation is rejected before model loading.

## Launch

Use the model/training environment for the launcher:

```sh
AVAILABLE_GPUS=6,7 bash run-commands/ahc039/hinge.sh
AVAILABLE_GPUS=6,7 bash run-commands/ahc058/hinge.sh
```

To resume AHC058 alone on GPUs 6 and 7 using the current YAML:

```sh
AVAILABLE_GPUS=6,7 TTT_CONFIG=configs/ahc058.yaml \
sh run-commands/ahc058/hinge.sh \
    --resume runs/ahc058-hinge-1217-0849-triout106 --evaluation-backend local
```

This uses the standalone evaluator, without the paired suite's RAM planner or
three-candidate admission limit. `local_eval_workers` is the exact configured
candidate-worker count; Ray case tasks still share the available evaluation CPUs.
The current YAML supplies rollout counts, evaluation budgets, and workers on resume.

The ordinary YAML/CLI controls for training, generation, parent selection,
`--local-eval-workers`, `--eval-python`, and `--resume` still apply. The default
presets use `context_short: true` (32768 total context, 26000 first-phase tokens).
They use the AHC initial states and evaluator, not the entire TTT training recipe.
AHC currently uses the local evaluation backend; nonempty Nibi/Vulcan routes
and the shared AC queue are rejected rather than silently using a wrong interpreter.

## Evaluation contract

- Source: TTT-Discover commit `6c40e82dab9d5de7416ac873ad5cd3106084aaed`.
  `examples/ahc/sources.json` retains the upstream hashes and records two local
  extensions for configurable case time limits and CPU reservations. The adjacent
  `cache_manifest.json` pins the official download, inputs, and testers.
- Exact upstream task text and raw/unfenced parent code. The prompt uses the
  configured `target`, `budget_s`, and `coder_reasoning_effort`; their upstream
  values reproduce the original prompt. The wrapper's date changes daily, as upstream;
  rendered prompts are saved with the ordinary rollout artifacts.
- AHC039 starts from the complete official C++ program with raw value 3755.4;
  AHC058 starts with empty code and raw value 0. Seeds are duplicated into the
  configured initial archive slots, at timestep -1. This does not fix the model RNG.
- Full cached test cases in seed order **0–149**, never the 50-case metadata or
  lite fallback. Compile once with the exact upstream C++20 flags and score with
  the unchanged testers. Raw score is the mean of 150 case results; reward is
  raw/1500 for AHC039 and raw/3000000 for AHC058.
- Preserve upstream early stopping, placeholders, and positive partial-failure
  reward. Only all-accepted candidates enter the archive. Per-case diagnostics
  are saved in rollout metrics, not inserted into subsequent prompts.
- `budget_s` controls the CPU allowance **per case**, including all 150 inputs.
  The elapsed allowance is `budget_s + 0.5`; the shell timeout is
  `ceil(budget_s + 0.1) + 1.5`. Upstream uses `budget_s: 2`.
  Compilation has 60 seconds, with 1 GiB judged RSS (2 GiB address-space guard).
- `sandbox_timeout_s` is an independently configurable whole-candidate watchdog.
  Upstream's outer wait is 8000 seconds; its `eval_timeout=530` is ignored.
  Our watchdog also cleans up owned processes, even when set below 60 seconds.
- `local_eval_workers` sets candidate concurrency directly, without clamping
  it to the available CPU count. Their 150-case jobs share one
  Ray cluster bounded by available evaluation CPUs, with `eval_cpus` reserved per
  case (upstream: 2). `reward_workers` is accepted for shared-config compatibility;
  `local_eval_workers` controls AHC candidate concurrency. The pool never multiplies
  the CPU allocation by 150. Candidate Ray jobs and
  native descendants are reaped separately; the pool exits when its trainer exits
  or replaces itself during a restart.
- Resume verifies evaluator/input/toolchain identity. Best source exports as
  `best_code.cpp`; plots use the raw mean score. Timing and the starter's own
  randomness can change measured scores across runs and CPUs.

## Checks

```sh
../env_cpp/bin/python3 -m pip install pytest PyYAML
../env_cpp/bin/python3 -m pytest tests/test_ahc.py -q
../env_cpp/bin/python3 -m evaluation.ahc_worker --check ahc039
```

The portable tests check prompt/seed/parser/reward parity against the pinned
source, configuration, CPU budgeting, cache hashes, resume identity, and C++
exports. Linux integration tests exercise the actual compiler and 150-case
evaluation when `TTT_TEST_AHC_LINUX=1` is set and preflight succeeds.
