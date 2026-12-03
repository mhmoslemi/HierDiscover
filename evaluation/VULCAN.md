# Vulcan CPU evaluation

On B200/B300, `ssh Vulcan` must work without an interactive password prompt.
All selected Slurm jobs must already be running and belong to that SSH user.
One HierDiscover run at a time owns the selected allocations' evaluation pools.
Stop the old run before launching a replacement on those allocations.

Set these fields in the CPU problem YAML used by the launcher:

```yaml
vulcan: true
vulcan_host: Vulcan
vulcan_job_ids: [2734895, 2734983]
vulcan_python: /home/mmoslem3/scratch/unsloth_env/bin/python
```

The Python environment must exist on Vulcan's shared filesystem, be usable on
the compute nodes, and contain the task's dependencies. Match the B200 NumPy
version because sandbox return values use the existing pickle format. Denoising
also needs its dataset cache and dependencies available on Vulcan.

Check the connection, environment, and a NumPy result from each allocation from B200
before loading any model:

```sh
python -m evaluation.vulcan --config configs/erdos.yaml
```

Then launch or resume with the usual problem command. These fields follow the
current launch YAML on resume. Every CPU preset defaults to `vulcan: false`;
false keeps local evaluation.

Programs are extracted and preprocessed using the existing problem code, then
sent over one persistent SSH connection. The login broker starts **one persistent
`srun` per selected allocation**, with `NumCPUs // 2` worker ranks. Each rank uses
`--cpus-per-task=2 --hint=nomultithread --cpu-bind=threads`; Slurm assigns exclusive
CPU pairs without `--overlap`. Workers also verify two distinct physical cores,
and the broker rejects overlapping CPU masks on the same node.

`--mpi=none` disables unnecessary PMIx startup. `--mem=0` shares the allocation's
memory between evaluation steps. No GPUs are requested. Each worker calls the
unchanged sandbox for each program, which still starts a fresh Python subprocess.
Only the lightweight worker persists between programs.

The login broker uses one selector loop, with no evaluation threads or per-program
launchers. Each compute worker has its own internal TCP connection to that broker;
large result bodies spool out of login RAM and stream back over SSH without mixing
messages from different workers. Compute-to-login TCP connectivity is required.
Bootstrap sources and credentials live in a private shared-home temporary directory
(0700 directory, 0600 files); only paths are passed in command-line arguments.

These two 100-CPU jobs provide at most 100 concurrent evaluations: 50 per job,
also bounded by how many rollouts are ready. A queue distributes work
round-robin across both jobs and reuses each job's workers as they become free. A job ID cannot
appear twice in the list. For one allocation, use `vulcan_job_ids: [2734895]`.
Additional work queues; waiting for CPU resources
does not consume `sandbox_timeout_s`. The unchanged sandbox runs on Vulcan and
enforces that timeout after launching the generated program. Results, captured
output, and exceptions return as each evaluation finishes. Prompts, program
budgets, reward formulas, and GPU generation/training configuration are unchanged.
AC1's independent sandbox verifier also runs on Vulcan.

In this mode `cpu_pool_eval`, `eval_cpus`, and `reward_workers` do not choose the
remote worker count or CPU placement. The job allocation determines capacity,
and each remote sandbox is bound to two CPUs with two native-library threads.

Transient SSH/Slurm failures are retried instead of producing zero rewards.
Interrupting the run or closing its SSH connection cancels its own steps, including
queued work. Cleanup never cancels the user's allocation or another run's steps.
Expired allocations require a new job ID in the launch YAML.

## Recovery

A normal program exception or timeout returns its ordinary failure result and
leaves the persistent worker usable. Infrastructure errors from a worker are
resubmitted through the existing client retry path, without zero rewards.

If a rank disappears or its persistent Slurm step exits, the broker fails that
pool's unfinished requests and restarts only that allocation's pool. Those
programs are resubmitted; the other allocation's evaluations keep running.
Launch errors include the job ID and bounded Slurm diagnostics. Cleanup uses
existing processes and never needs to allocate a thread to report an error.

If SSH disconnects, one thread reconnects while other pending evaluations wait.
Only unfinished requests are resubmitted. Startup validates every worker before
model loading. Failed initial connections also retry. Delays start at 2 seconds
and increase to at most 60 seconds;
retries continue until recovery or until the run is interrupted. The console
reports the failure immediately and repeats its status at most every 30 seconds.

Each resubmission uses the same program, entrypoint, and sandbox timeout. The
timeout starts when the generated program launches, and each attempt gets the
full timeout. Ordinary generated-program failures and timeouts return their
normal evaluation results and are not retried. Pending infrastructure retries
are not counted as completed evaluations.

Broker heartbeats distinguish a healthy SSH transport from a stalled dispatcher.
The client writes without holding its pending-state lock and can close a blocked
SSH writer. Compute-side monitors interrupt active sandbox cleanup on broker EOF
or 45 seconds without broker contact. A separate 120-second startup/finalization
grace guards against a worker that never launches or returns its result; this is
infrastructure recovery and does not shorten the program's sandbox timeout.

Closing a run closes its worker sockets and signals only its own `srun` process
groups. It does not send allocation-wide cancellation commands. Reconnecting
creates a new authenticated pool generation; stale workers cannot complete new
requests. Bootstrap files and result spools are cleaned up with the session.

For manual cleanup, target only explicit numbered steps such as
`scancel 2734895.123`. Never signal the allocation IDs themselves, including
`scancel --signal=KILL 2734895`: on Vulcan this also ended the allocation's batch
process. Requeueing retains the ID but does not retain the running resources.

Recovery cannot unlock a private key, approve Duo, or replace an expired Slurm
allocation automatically. Reestablish `ssh Vulcan` on the GPU server when
authentication is needed. For expired allocations, restart with `--resume` and
valid job IDs in the launch YAML. No retry changes prompts, rewards, model
generation, training configuration, or local CPU placement.

## Telegram phone alerts

Create a bot with [@BotFather](https://t.me/BotFather), then send `/start` to your
new bot. Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in the GPU server's launch
environment. Alternatively, create `.runtime/vulcan-telegram.json` inside that
server's checkout, with permissions `600`:

```json
{"bot_token": "YOUR_BOT_TOKEN", "chat_id": "YOUR_PRIVATE_CHAT_ID"}
```

The environment takes precedence over the private file. `.runtime/` is ignored
by Git; credentials are never written to run configs or logged. A local private
file does not configure a different GPU server: copy it securely to the same
relative path in that server's checkout, or configure its environment there.

From the GPU server, test delivery without loading a model or connecting to SSH:

```sh
python -m evaluation.vulcan_alerts --test
```

Only Vulcan CPU evaluation runs use these notifications:

- 🟢 **New run best:** silent, with the run name, completed step, metric, new
  value, and previous value. Sent after saving the step checkpoint and only for
  a strict improvement. Every improving step can notify, without a time limit
  between new-best messages. Live improvements during evaluation do not notify.
- 🔴 **Errors:** notification enabled, including SSH/authentication failures,
  Slurm/worker failures, generated-program errors/timeouts, and fatal run
  exceptions. Identical repeated errors are limited to one notification every
  five minutes per evaluator; distinct errors can notify immediately. Ordinary
  program failures retain their normal rewards and are not retried.
- 🔵 **Recovery:** silent, when a connection or interrupted evaluation recovers.

Colored emoji mark the message type; Telegram text itself has no arbitrary
font-color setting. `disable_notification=true` makes best/recovery messages
silent; error messages explicitly use `false`. Phone/app notification settings
still control sound. Messages identify the run, submitting host, and Slurm jobs.

Telegram uses a bounded background queue and a 10-second HTTP timeout; slow or
failed phone notification delivery never blocks evaluation or reconnection.
At run exit, pending notifications have up to 12 seconds to finish. Local CPU
evaluation and GPU evaluation modes do not enable these alerts. Telegram's
[sendMessage API](https://core.telegram.org/bots/api#sendmessage) requires the bot
token and the recipient chat ID.
