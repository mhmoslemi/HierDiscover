# AC1, AC2, and Hadamard on one B300 server

From the repository root, inspect this host's launch plan, then start it:

```sh
sh run-commands/ac1-ac2-hadamard-b300.sh --dry-run
sh run-commands/ac1-ac2-hadamard-b300.sh
```

Change `EVAL_WORKERS=75` near the top of the shell runner to set the total shared
worker count. A command-line `--workers N` overrides that setting for one launch.

The default deployment runs AC1 on GPUs **0,1**, AC2 on **2,3**, and Hadamard on
**4,5**. Each job has its own vLLM engines, trainer, adapters, archive, checkpoints,
supervisor, logs, temporary files, and compilation caches. All three submit to
one FIFO evaluator with **75 workers total**, each pinned to two distinct logical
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
alongside the suite creates another CPU pool outside the shared 75-worker limit.
The suite's `--tasks` option provides a single-task run with the shared backend.

## CPU and RAM planning

The host must expose 150 logical CPUs for the default evaluation pool **plus**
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
