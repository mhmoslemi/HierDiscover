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

After `[checkpoint] completed step X; resume at step X+1`, stop the trainer
before the next step has saved rollouts or submitted evaluations. You can then
add, remove, or replace IDs in the YAML `evaluation.nibi` / `evaluation.vulcan`
lists and use the usual `--resume` command. No worker cleanup command is needed.
`--nibi-jobs` / `--vulcan-jobs` can also override the selected lists.

At this boundary, resume asks this run's old idle worker steps to exit and
creates a fresh remote spool and worker pool on the selected allocations. This
also recreates workers removed by cleanup, even when the IDs are unchanged.
Removed allocations can have expired; they do not need to become available
again. Slurm allocations and unrelated processes are never cancelled. A retained
allocation with an ambiguous stale worker heartbeat still requires inspection;
the controller will not launch overlapping workers blindly.

Training checkpoints, adapters, archives, and past evaluation requests/results
are untouched. `pool_history/` records worker-pool changes. The new pool accepts
only tasks from the checkpoint's next step onward. If startup is interrupted,
resume again with the same requested settings.

An unfinished step still requires its original job IDs and evaluator source.
Changing IDs is rejected if the next step has any saved rollouts, routing
assignments, or evaluation requests; it does not discard or repeat them. Other
evaluation settings and cluster endpoints remain pinned. Older single-cluster
runs keep their original cluster: set `local: false`, populate that cluster's
YAML job list, and leave the other list empty. Routed runs may add/remove
clusters at the boundary, with at least one remote cluster remaining.

If the old jobs died during an unfinished step and you choose to regenerate that
step from the last completed checkpoint, stop the trainer and run:

```sh
python3 run-commands/restart-unfinished-step.py runs/<your-run>
```

This explicitly abandons the unfinished step, force-kills only this run's remote
workers and their descendants, and moves its step artifacts and evaluation bookkeeping
into `_restarted_steps/`. It keeps the checkpoint, adapters, completed-step
artifacts, and all Slurm allocations. Then use your usual `--resume` command with
the new YAML job IDs. The unfinished step's generation/evaluation starts again;
it is not an exact continuation of that partial step. If the recovery command is
interrupted, rerun it before starting the trainer.

At a clean checkpoint boundary, an older remote-scoring run can use the same
pool replacement described above. For an unfinished legacy run, the controller
instead uses the one-time execution-only upgrade. The controller backs up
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
