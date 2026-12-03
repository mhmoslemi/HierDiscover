# Vulcan CPU evaluation

On B200/B300, `ssh Vulcan` must work without an interactive password prompt.
All selected Slurm jobs must already be running and belong to that SSH user.
Their allocated CPUs are shared by all HierDiscover runs selecting those jobs.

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
sent over one persistent SSH connection. Each evaluation uses an independent
`srun --jobid=... --exact --nodes=1 --ntasks=1 --cpus-per-task=2` step. Slurm assigns
two CPUs within the selected allocation without overlapping other evaluation
steps. `--hint=nomultithread --cpu-bind=threads` binds one hardware thread per core.
`--mem=0` shares the allocation's memory between steps without reserving all of
it separately for every evaluation. No GPUs are requested.

These two 100-CPU jobs provide at most 100 concurrent evaluations: 50 per job,
also bounded by how many rollouts are ready. A shared queue distributes work
across both jobs and reuses each job's slots as they become free. A job ID cannot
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

A failed Slurm step resubmits only that program. Other evaluations on the same
SSH connection keep running. Errors include the job ID, process exit status,
and Slurm stderr, including when the request pipe breaks before launch.

If SSH disconnects, one thread reconnects while other pending evaluations wait.
Only unfinished requests are resubmitted. Failed initial connections also retry
before model loading. Delays start at 2 seconds and increase to at most 60 seconds;
retries continue until recovery or until the run is interrupted. The console
reports the failure immediately and repeats its status at most every 30 seconds.

Each resubmission uses the same program, entrypoint, and sandbox timeout. The
timeout starts when the generated program launches, and each attempt gets the
full timeout. Ordinary generated-program failures and timeouts return their
normal evaluation results and are not retried. Pending infrastructure retries
are not counted as completed evaluations.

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
