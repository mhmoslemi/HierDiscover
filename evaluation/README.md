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

No Slurm allocation is submitted or cancelled. Each selected allocation must
belong to you, be running, and have enough CPU, memory, and remaining time.
See [Nibi](NIBI.md) and [Vulcan](VULCAN.md) for allocation and transport details.

## Resume

Keep the run's `evaluation_routes`, `nibi_eval`, and `vulcan_eval` directories,
as applicable, along with the remote scratch spools. Assignments are saved before
dispatch, and local results are saved before delivery to training. Resume reuses
completed local results, reruns unfinished local evaluations, and reconnects to
the original remote tasks. A disconnected or failed remote task is never
silently resubmitted locally or to the other cluster.

The resource dictionary, evaluation settings, and endpoints must still match on
resume. New execution-only runs also pin the evaluator source revision.

An older remote-scoring run is upgraded once on resume. The controller backs up
its evaluation metadata in `before_execution_upgrade/`, asks only that run's old
worker steps to exit cooperatively, and waits for already claimed tasks to finish
under their original code. It then collects completed rewards and starts execution-only
workers in a new remote spool inside the same allocations. Never-claimed tasks
can be dispatched there; completed programs are not rerun. The Slurm allocations
and unrelated processes are not cancelled. An interrupted upgrade continues from
its saved plan.

A legacy task that already failed, or was claimed without a saved result, stops
the upgrade with an explicit error. Its raw output was not saved by the old worker,
so this change cannot recover it or silently repeat its generated program. New
runs save the raw output, allowing local verification to restart without remote
re-execution. Keep both old and new spools and the upgrade backup.
