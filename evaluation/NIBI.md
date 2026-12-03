# Nibi CPU evaluation

## AC2 and Erdős: local + Nibi

The AC2 launch YAML enables both the existing local evaluator and Nibi:

```yaml
nibi: true
nibi_host: Nibi
nibi_job_ids: [29403095, 29403362]
nibi_python: /home/mmoslem3/scratch/unsloth_env/bin/python
nibi_tail_evals: 0
nibi_retry_local_timeouts: false
vulcan: false
```

Erdős uses the same hybrid routing with one separate allocation. Its launch
YAML, `configs/erdos.yaml`, contains:

```yaml
nibi: true
nibi_host: Nibi
nibi_job_ids: [29404936]
nibi_python: /home/mmoslem3/scratch/unsloth_env/bin/python
nibi_tail_evals: 30
nibi_retry_local_timeouts: false
vulcan: false
```

This one 100-CPU allocation provides up to 50 remote sandboxes in addition to
local evaluation. Program timeouts on either site are final for this preset.
Both AC2 and Erdős explicitly disable local program timeout retries. The timeout
retry option defaults to `true` only when omitted from a custom launch YAML.

Resume the run with its usual command and `--resume runs/<run-name>` after the
current step finishes. These remote settings follow the launch YAML on resume;
the saved model, optimizer, search state, and advantage settings retain their
existing resume behavior. Set `nibi: false` to return to local-only evaluation.

AC2 fills available local evaluation slots first for every submission. Nibi takes
overflow when local slots are occupied. Its `nibi_tail_evals: 0` disables forced
remote placement for the end of a batch.

Erdős retains `nibi_tail_evals: 30`: its final 30 submissions go directly to Nibi.
This means order of submission, rather than which programs finish last; an Erdős
batch with 30 or fewer rollouts uses Nibi for all of them. Malformed responses
still count toward the batch position but do not launch a sandbox.

With `nibi_retry_local_timeouts: true`, a local sandbox timeout releases its local
slot and queues the same candidate on Nibi with the full configured sandbox timeout. That rollout stays pending
until the remote attempt returns. Only the remote result contributes to its
reward, archive entry, and training example. Local program errors and invalid
constructions keep their ordinary results. A program timeout on Nibi is final;
SSH and worker infrastructure failures use the existing remote retry mechanism.
These infrastructure retries remain enabled when program timeout retries are
disabled; connection failures do not become candidate failure rewards.

Local CPU affinity, worker counts, RAM admission, and sandbox limits retain their
current settings. Nibi uses the existing persistent Slurm worker implementation:
each worker owns two physical CPU cores. Two running 100-CPU allocations provide
up to 100 remote sandbox slots in addition to the local capacity. Waiting for a
remote slot does not consume the sandbox timeout. Cleanup stops only this run's
worker steps, leaving the allocations intact.

Both sites use the same extracted candidate, parent construction, preprocessing,
entrypoint, scientific verifier, and reward calculation. Nibi's two-core placement
can differ from the existing local placement, and wall-clock-limited searches can
produce different constructions on different hardware. Prompt, generation, and
training configuration are not altered by this mode. Rollout metadata records
`evaluation_site` and `local_timeout_retry` for completed hybrid evaluations.

The GPU server must already have a working noninteractive `Nibi` SSH alias, and
the selected jobs must be running and owned by that user. The Python environment
must be available on the compute nodes with the task's dependencies, including a
NumPy version compatible with the GPU server's result deserialization. One run
owns these selected evaluation pools at a time. Remote startup waits and retries
until the connection and worker pools are ready. The existing optional Telegram
alerts identify the cluster as Nibi.

## AC1: Vulcan + Nibi, remote only

`configs/ac1.yaml` keeps the existing Vulcan allocation and adds three Nibi jobs:

```yaml
vulcan: true
vulcan_host: Vulcan
vulcan_job_ids: [2734895]
vulcan_python: /home/mmoslem3/scratch/unsloth_env/bin/python
nibi: true
nibi_host: Nibi
nibi_job_ids: [29409241, 29409056, 29409057]
nibi_python: /home/mmoslem3/scratch/unsloth_env/bin/python
```

The 100-CPU Vulcan allocation provides 50 sandbox slots. Each 60-CPU Nibi
allocation provides 30, giving 140 concurrent evaluations across 280 cores.
Actual capacity is read from the running allocations. Neither construction nor
independent verification launches a local sandbox.

Evaluations take an available slot from a shared queue. When a cluster finishes
an evaluation, its slot can take the next candidate immediately; there are no
fixed per-cluster batches or final-30 rule for AC1. Within Nibi, the existing
broker distributes work across whichever of the three allocations have idle
workers. Each candidate retains its cluster slot through AC1's independent
verification, so Nibi candidates do not queue their verification on Vulcan.

Both clusters retain the existing sandbox timeout, two-core placement, reward
formula, and infrastructure retries. A generated program error or timeout keeps
its ordinary failure result. An infrastructure retry holds only that cluster's
slot; healthy slots can continue evaluating other candidates. Step-best
notifications are sent once, and transport alerts identify their own cluster.

The GPU server needs both noninteractive SSH aliases, `Vulcan` and `Nibi`.
All four allocations must be running and available to this run. Stop the old
run after its step checkpoint completes, deploy the updated code and YAML, and
resume using the same AC1 launcher. Remote settings come from the launch YAML
even when the saved run previously used only Vulcan. Set `nibi: false` to return
AC1 to its existing Vulcan-only mode. Cleanup closes this run's worker steps,
not the allocation jobs.

## Local validation

Local checks, with simulated transports and no server connections:

```sh
python3.11 -m unittest discover -s tests -p 'test_hybrid_cpu.py'
python3.11 -m unittest discover -s tests -p 'test_vulcan*.py'
python3.11 -m unittest discover -s tests -p 'test_remote_cpu.py'
```

Live Nibi execution was not validated as part of this change.
