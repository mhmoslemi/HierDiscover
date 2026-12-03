# Local + Nibi CPU evaluation

The AC2 launch YAML enables both the existing local evaluator and Nibi:

```yaml
nibi: true
nibi_host: Nibi
nibi_job_ids: [29403095, 29403362]
nibi_python: /home/mmoslem3/scratch/unsloth_env/bin/python
nibi_tail_evals: 30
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
The timeout retry option defaults to `true`, preserving AC2's existing behavior.

Resume the run with its usual command and `--resume runs/<run-name>` after the
current step finishes. These remote settings follow the launch YAML on resume;
the saved model, optimizer, search state, and advantage settings retain their
existing resume behavior. Set `nibi: false` to return to local-only evaluation.

Before the final 30 submissions of each step, available local and remote slots
both take work. The final 30 submissions go directly to Nibi. This means order
of submission, rather than which programs finish last; a batch with 30 or fewer
rollouts uses Nibi for all of them. Malformed responses still count toward the
batch position but do not launch a sandbox.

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

Local checks, with simulated transports and no server connections:

```sh
python3.11 -m unittest discover -s tests -p 'test_hybrid_cpu.py'
python3.11 -m unittest discover -s tests -p 'test_vulcan*.py'
```

Live Nibi execution was not validated as part of this change.
