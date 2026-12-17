# Discovery jobs on one B300 server

## AC1, AC2, and resumed RNA

```sh
sh run-commands/ac1-ac2-rna-b300.sh --dry-run
sh run-commands/ac1-ac2-rna-b300.sh
```

This runner uses **71 evaluation workers total**:

| Job | GPUs | Evaluation workers | Reserved logical CPUs |
| --- | --- | --- | --- |
| AC1 | 0,1 | Shares the 56-worker FIFO with AC2 | 112 shared with AC2 |
| AC2 | 2,3 | Shares the 56-worker FIFO with AC1 | Same 112 CPUs |
| RNA | 4 | 15 private local workers | 30 private CPUs |

RNA keeps `eval_cpus=1`: each candidate runs on one logical CPU. Its full
30-CPU reservation stays outside the AC queue, including spare SMT threads and
held-out reporting. The launcher separates whole cores between the pools and
reserves model/training cores separately. It therefore needs **142 evaluation
CPUs plus the model cores**, not an extra 30 CPUs on top of the 71-worker budget.

AC1/AC2 start fresh by default. RNA resumes
`runs/denoising-hinge-1211-0937-triout100` from the checkpoint's `next_step`;
it does not replay a finished step or use pending-evaluation recovery flags.
The synced local log records step 17 completed and next step 18, but the actual
checkpoint controls the restart. The launcher reads the current
`configs/ac1.yaml`, `configs/ac2.yaml`, and **`configs/denoising.yaml`** on each
explicit launch. RNA's updated rollout counts, archive capacity, and evaluation
budgets come from that YAML through the normal resume configuration logic.
Its worker count, GPU, private CPU allocation, and B300 evaluation Python are
deployment overrides; no copy of the old recovery YAML is used.

Override a run, configuration, or worker split when needed:

```sh
sh run-commands/ac1-ac2-rna-b300.sh --rna-resume runs/ANOTHER_RNA_RUN
sh run-commands/ac1-ac2-rna-b300.sh --ac1-resume runs/AC1_RUN --ac2-resume runs/AC2_RUN
sh run-commands/ac1-ac2-rna-b300.sh --workers 71 --rna-workers 15
```

RNA uses `/home/mhm/unsloth_optical/bin/python` for evaluation, matching its
standalone B300 launcher; `--rna-eval-python` changes that path. The manifest
records both evaluation pools. RNA's log is `rna.log`; it never connects to the
shared AC evaluator. A shared-service restart does not restart the RNA job.

## AHC039 and AHC058

```sh
sh run-commands/ahc039-ahc058-b300.sh --dry-run
sh run-commands/ahc039-ahc058-b300.sh
```

| Job | GPUs | Evaluation workers | Reserved logical CPUs |
| --- | --- | --- | --- |
| AHC039 | 0,1,2,3 | Shares the 110-worker FIFO with AHC058 | 220 shared with AHC058 |
| AHC058 | 4,5,6,7 | Shares the 110-worker FIFO with AHC039 | Same 220 CPUs |

A suite of only AHC tasks gives every worker one whole physical core, and each
worker runs one candidate's 150 cases in order on it. The host's 16 faster
cores (`FAST_CORES` in the script, passed as `--model-core-ids`) go to the model
jobs, 8 per run, so all evaluation workers run at the same speed. Set
`EVAL_WORKERS`, `MODEL_CORES_PER_RUN` or `FAST_CORES` in the environment to
change the split. Rollout counts, learning rate, time limit and watchdog come from
`configs/ahc039.yaml` and `configs/ahc058.yaml`; details are in
`run-commands/ahc/README.md`. Task console logs are `ahc039.log` and `ahc058.log`.

## AC1, AC2, and Hadamard

From the repository root, inspect this host's launch plan, then start it:

```sh
sh run-commands/ac1-ac2-hadamard-b300.sh --dry-run
sh run-commands/ac1-ac2-hadamard-b300.sh
```

Change `EVAL_WORKERS=71` near the top of the shell runner to set the total shared
worker count. A command-line `--workers N` overrides that setting for one launch.

The default deployment runs AC1 on GPUs **0,1**, AC2 on **2,3**, and Hadamard on
**4,5**. Each job has its own vLLM engines, trainer, adapters, archive, checkpoints,
supervisor, logs, temporary files, and compilation caches. All three submit to
one FIFO evaluator with **71 workers total**, each pinned to two distinct logical
CPUs. A free worker starts the oldest queued request. Completion order can differ.
Each task's timeout starts when its sandbox starts, excluding queue waiting.
Final scoring and Hadamard's startup seed evaluations use the same shared slots.

The launcher reads `configs/ac1.yaml`, `configs/ac2.yaml`, and
`configs/hadamard.yaml` on each explicit launch. It does not maintain duplicate
task presets or hardcode their timeouts, rollout counts, targets, or learning rates.
The shared deployment overrides GPU placement, the B300 checkpoint/runtime,
evaluation routing, worker count, and `eval_cpus=2`. Each YAML's
`local_eval_workers` is inactive in shared mode. Hinge is the default when a YAML
does not specify `advantage_mode`.

The supervisor retains a private launch snapshot for automatic crash recovery.
YAML edits apply on the next explicit launch; they do not change an active batch.
Manual checkpoint resume preserves the existing model/training/search compatibility
rules while refreshing the supported launch and evaluation settings.

## Configuration and restart

Use another YAML for one task, or start a subset:

```sh
sh run-commands/ac1-ac2-hadamard-b300.sh --ac2-config /path/to/ac2.yaml
sh run-commands/ac1-ac2-hadamard-b300.sh --tasks ac1
```

Resume each task independently with its discovery run directory, not the suite
directory:

```sh
sh run-commands/ac1-ac2-hadamard-b300.sh \
  --ac1-resume runs/AC1_RUN \
  --ac2-resume runs/AC2_RUN \
  --hadamard-resume runs/HADAMARD_RUN
```

The manifest and console logs are under the printed `runs/b300-suite-...`
directory. `manifest.json` records GPU/CPU assignments, commands, YAML paths and
preflight hashes, RAM estimates, process status, and each discovered run directory.
Task console logs are `ac1.log`, `ac2.log`, and `hadamard.log`;
`evaluation.log` belongs to the shared service. A failed task does not stop the
other tasks. The suite restarts a crashed evaluator with its saved queue up to
three times (`--service-restarts`); clients reconnect. Interrupting the suite
stops only its own jobs and evaluator.

## Existing standalone scripts

The existing individual launchers still work without the shared service:

```sh
AVAILABLE_GPUS=0,1 sh run-commands/ac1/hinge-b300.sh
AVAILABLE_GPUS=2,3 sh run-commands/ac2/hinge-b300.sh
AVAILABLE_GPUS=4,5 sh run-commands/hadamard/hinge-b300.sh
```

Those commands use their YAML's ordinary evaluation settings and worker count.
Use them when running independently. Starting an ordinary local-evaluation job
alongside the suite creates another CPU pool outside the shared 71-worker limit.
The suite's `--tasks` option provides a single-task run with the shared backend.

## CPU and RAM planning

The host must expose 142 logical CPUs for the shell runner's evaluation pool **plus**
CPU cores for the model jobs. The launcher reserves six whole physical cores per
job by default, keeping SMT siblings together, and refuses to reuse evaluation
CPU pairs. `--model-cores-per-run`, `--cpu-ids`, and `--workers` can adapt this to
the machine. GPU IDs can be changed with `--ac1-gpus`, `--ac2-gpus`, and
`--hadamard-gpus`; overlapping or occupied GPU assignments are rejected.

Host RAM is shared physically. The default planning allowances are 320 GiB per
model job, 1 GiB per evaluator, and 128 GiB for the host. Remaining available RAM
is divided into separate activation-offload budgets for the jobs, each at least
64 GiB. These are planning estimates, **not sandbox memory limits**; actual
generated programs can use more. Inspect the printed plan and adjust
`--model-ram-reserve-gib`, `--eval-ram-per-worker-gib`, `--host-reserve-gib`, or
`--offload-budget-gib` for measured workloads. Smaller offload budgets may select
the existing model-sharded training fallback.

The default checkpoint is `/home/mhm/models/gpt-oss-120b`; use
`--coder-model-name` to change it. `--runtime-root` chooses the fast-runtime parent;
by default it uses `/dev/shm/ttt-b300-suites` when available. Each launch and each
job gets a distinct subdirectory. Temporary files use separate short paths under
`/dev/shm/ttt-<hash>` (or `/tmp/ttt-<hash>`) so vLLM's Unix socket paths fit the
operating-system limit, including when `--runtime-root` is long.
Run `--help` for all deployment options.
