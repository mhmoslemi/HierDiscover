# CPU evaluation resources

AC1, AC2, Erdős, and circle packing use this evaluation block in their YAML:

```yaml
evaluation:
  local: true
  nibi: []
  vulcan: []
```

Put existing, running Slurm allocation IDs in either list, as integers or strings.
For example, `nibi: [123456, 123457]` selects two Nibi allocations. Empty lists
disable that cluster. Circle packing selects `local: false`, `nibi: []`, and
`vulcan: [2734895]` in `configs/circle_packing.yaml`; its sequential B200 launcher
reads those resources from YAML too.

| Local | Remote lists | Scheduling |
| --- | --- | --- |
| `true` | Both empty | Existing local evaluation pool only |
| `true` | At least one nonempty | Fill free local slots first, send overflow to remote queues |
| `false` | At least one nonempty | Remote sandbox execution; local verification/scoring |
| `false` | Both empty | Configuration error before model loading |

Local slots follow the existing CPU allocation and memory admission settings.
With remote overflow enabled, OS-scheduled evaluation is also capped by the
available CPU budget. A newly submitted candidate uses a local slot when one
is free. Otherwise, the router balances outstanding work relative to each
cluster's capacity; each cluster then balances its own allocations. Already
assigned remote work stays remote, including when a local slot later becomes free.

Both clusters execute generated programs inside the existing CPU sandbox. After
execution, they return the output and diagnostics as data, without computing a
reward. The training host applies the same trusted verification/scoring methods
used by local evaluation, for AC1, AC2, Erdős, and circle packing. Any evaluator
calls made by the generated program itself remain part of that program's remote
sandbox execution.

`sandbox_timeout_s` still limits the generated program. Final local verification
has no separate deadline, including no former remote 120-second timer. Verification
runs in background threads on the host's available CPUs, without reserving cores
or using GPUs. AC1 keeps its configured local verifier subprocess behavior.
Verification concurrency is bounded by available CPUs divided by `eval_cpus`;
other local work shares these CPUs through the OS scheduler.

Raw sandbox outputs are saved under `<backend>_eval/executions/` before local
verification starts. Verified rewards are saved under `<backend>_eval/results/`.
Remote execution sends the returned value and the same captured diagnostics that
local evaluation uses. Local sandbox behavior, log capture, rollout metadata,
and model observations are unchanged.
The transfer thread does not wait for scoring, and logs report the local
verification backlog separately. No reward or archive candidate is delivered
until verification finishes. The training objective and advantage math are unchanged.

Launch the usual problem script after editing its YAML. The AC1 B300 launcher
also follows the YAML. An explicit `--evaluation-backend local|nibi|vulcan`
overrides the dictionary and selects the existing single-backend behavior.
`--nibi-host/python/root` and `--vulcan-host/python/root` can configure separate
cluster connections. Both default to the existing cluster SSH aliases and
`/home/mmoslem3/scratch/unsloth_env/bin/python`.

Nibi evaluations for AC1 and Erdős default to **10 GiB per evaluation** (10240
MiB), including resumes of runs saved with the old 2 GiB cap. An explicit
`--nibi-memory-mb` overrides this default. Startup prints the effective limit;
worker counts are bounded by both allocated CPUs and total allocated RAM.

No Slurm allocation is submitted or cancelled. Each selected allocation must
belong to you, be running, and have enough CPU, memory, and remaining time.
See [Nibi](NIBI.md) and [Vulcan](VULCAN.md) for allocation and transport details.

## Resume

Stop the trainer and use the usual command:

```sh
sh run-commands/ac1/hinge-b300.sh --resume runs/<your-run>
```

Every normal `--resume` restores the last saved training checkpoint and starts
its next step from scratch. For example, a checkpoint through step 7 restarts
step 8 with newly generated rollouts, even if some of step 8 was already evaluated
or trained. The checkpoint's adapter, optimizer, archive, and hinge frontier are
restored together. Partial rollouts, evaluations, and gradients are not reused.

Local-only resume (`--evaluation-backend local`, or empty remote lists in YAML)
makes no SSH calls and performs no remote cleanup. Old evaluation bookkeeping is
backed up locally; remote workers and allocations are left alone.

You can add, remove, or replace job IDs in YAML before resuming. Remote resume releases
only this run's old evaluator workers and their children, then creates fresh
remote worker pools using the current YAML resources and evaluator code. It does
not wait for old evaluations to finish. Slurm allocations and unrelated processes
are kept. Expired jobs and already-cleaned remote scratch are supported; worker
cleanup still requires access to the old cluster if a saved remote identity exists.

Discarded step artifacts and evaluation bookkeeping are moved to
`_restarted_steps/` for inspection. The saved training checkpoint, its adapter,
and completed-step rollout directories are kept. Old recovery markers are moved
aside automatically. There is no separate restart command or recovery journal to
complete. If resume startup is interrupted, use the same normal command again.

Internal process handoffs for isolated GPU evaluation and in-progress overflow
handling continue the same batch. They are separate from stopping the run and
launching a new `--resume` command.
