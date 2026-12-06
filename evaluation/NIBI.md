# AC1 hinge evaluation on Nibi

Run `run-commands/ac1/hinge-b300.sh --evaluation-backend nibi` from the training host
for the existing Nibi-only setup. Without that flag, the launcher follows the
[evaluation resource dictionary](README.md), which also supports local overflow,
Vulcan, AC2, and Erdős. Circle packing has a dedicated [Vulcan launcher](VULCAN.md).
Generated programs run on Nibi; final verification and scoring run on local
CPUs. This also applies when local sandbox execution is disabled. There is no
Telegram integration. See the [execution/scoring split](README.md).

The defaults use SSH alias `Nibi`, Python
`/home/mmoslem3/scratch/unsloth_env/bin/python`, shared scratch directory
`/home/mmoslem3/scratch/hierdiscover-evaluation`, and these existing allocations:

| Allocation | CPU-based maximum at two CPUs per evaluation |
| --- | ---: |
| 29403095 | 50 |
| 29403362 | 50 |
| 29404936 | 50 |
| 29407145 | 50 |
| 29409056 | 30 |
| 29409057 | 30 |
| 29409241 | 30 |

Startup reads each allocation's actual `AllocTRES` CPU and total memory values.
It requires your jobs to be running on one node each, with enough remaining wall
time for an evaluation. Capacity is the smaller
of CPUs / `eval_cpus` and memory / (evaluation memory + 256 MiB worker overhead).
The evaluation memory default is 2048 MiB. Thus a job with **6 GiB total** can
host only two workers at the default budget; a displayed `6G` per CPU means
something very different. Startup prints the effective capacities and verifies
that worker CPU masks do not overlap.

Workers occupy exclusive steps inside these allocations; the launcher does not
submit or cancel allocations and does not evict other job steps. Busy allocations
fail startup instead of oversubscribing. Assignments balance unfinished work
divided by each allocation's capacity. Running tasks never move between nodes.

Override connection/resource settings with `--nibi-host`, `--nibi-python`,
`--nibi-root`, `--nibi-jobs` (comma-separated IDs), or `--nibi-memory-mb`.
SSH must already authenticate without interaction from the training host.
The Nibi Python environment needs NumPy and SciPy. Source code is copied into
an immutable bundle automatically; model weights stay on the training host.

## Disconnects and resume

One persistent SSH session performs bounded batch transfers. Detached Slurm
workers claim durable tasks and write results to scratch, so a lost connection
does not cancel computation.
Each run has a UUID; each rollout has a permanent step/group/rollout ID and input
digest. Repeated uploads acknowledge that task. They never launch it again.

The controller sends up to 32 requests or 8 MiB per batch, waiting at most ten
seconds between exchanges for small batches. A single oversized request
or result travels alone. Large backlogs drain without waiting between batches.
Every exchange checks all outstanding task IDs and returns completed results in
bounded pages. Local durable result files acknowledge receipt; only outstanding
IDs are requested again. An interrupted transfer never requeues a claimed task.

An exchange reconnects after 120 seconds without transfer or remote-handler
progress. Remote progress messages identify the stalled phase; slow exchanges
include handler timings. Retries back off to at most one per minute and continue
until connection recovery or user interruption. `--nibi-outage-s` now controls
the interval between outage warnings (default 300 seconds), not a training abort.
Startup transfers also retry. Worker CPU bindings are audited at startup; normal
exchanges check only supervisor heartbeats, at most once every 30 seconds.
A delayed heartbeat is reported separately from a confirmed worker failure.

Resume with:

```sh
run-commands/ac1/hinge-b300.sh --resume runs/<your-run>
```

Keep the run directory, its `nibi_eval` directory, and the remote scratch spool.
Saved candidates and results are reused. Partial batches generate only their
missing rollouts, with a fresh sampling seed namespace. Hinge training restores
the previous checkpoint and frontier before applying the unfinished update.
At a completed checkpoint boundary, edit `evaluation.nibi` in YAML and resume
to replace the job list and recreate worker pools. No manual cleanup is needed.
An unfinished step must keep its original jobs. Endpoints, evaluation settings,
and an unfinished batch's counts/prompts remain pinned. See the
[checkpoint-boundary rules](README.md#resume).

The transfer handler is separate from the immutable execution bundle. Transport-only
updates can work with existing runs. Older runs receive the one-time
[resume upgrade](README.md#resume) to local verification. Mid-step resumes
require the same evaluator source revision; a clean checkpoint-boundary restart
starts a new pool with the current execution bundle. Raw outputs and scored results are
saved separately, so an interrupted local check can resume without rerunning
the remote program.
On resume or after a lost upload reply, the controller first checks task IDs
remotely and uploads only missing requests. Partially published queue entries
are repaired without restarting claimed evaluations. Queue deadlines begin at remote publication,
so time spent waiting to upload during an outage does not consume them.

A program timeout is a terminal candidate result. A lost worker is an
infrastructure error, never a zero reward. Local verification uses the same
validity/failure classification as local evaluation and has no separate timeout. An ambiguous
claim is retained and **not automatically retried**. Inspect the task's
`started.json`, `worker.log`, and `result.json` under the remote run's `tasks/`,
and the allocation's `pools/<job>/srun.log`. Successful completion asks the worker
steps to exit; interruption keeps them available for resume. A clean checkpoint
resume recreates released workers. To extend a finished run, also increase
`--num-steps` explicitly.

If you stop during initial model loading, before a checkpoint or rollout exists,
the controller asks its unused worker steps to exit. A fresh launch also finds
abandoned startups in the same local `runs` directory and releases their unused
pools, including pools left by older versions or interrupted cleanup. It checks
the previous controller's lock, matching connection settings and allocations,
and both local and remote requests before doing so. Existing evaluations and
the Slurm allocations themselves are retained. Startup failures release any
unused sibling pools and include the last part of `srun.log` in the error.

Rerunning the plain launcher creates a fresh run, with a numeric suffix when
necessary to avoid a directory collision within the same minute. Once rollouts
exist, use `--resume` to continue that run and reuse its saved evaluations.

Pure remote evaluation still waits for results during an outage; it cannot
guarantee uninterrupted training. Actual Slurm behavior, authentication,
filesystem visibility, and the site's detached-process policy must be observed
when you launch it.
