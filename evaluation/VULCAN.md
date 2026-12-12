# Circle packing on B200 and Vulcan

AC1, AC2, and Erdős can also use Vulcan through the
[evaluation resource dictionary](README.md), alone or alongside local CPUs and Nibi.

From the B200 checkout, with the training environment active:

```sh
sh run-commands/circle_packing/b200-vulcan-26-32.sh
```

This runs C26 then C32 on GPU 5. Both use `num_steps` and the evaluation
resources from `configs/circle_packing.yaml`. A failed first run stops the sequence.

CPU evaluation uses existing Vulcan allocation **2734895**. Startup reads its
per-node CPU and memory grants and places an equal number of workers on each
node, bounded by the smaller node's capacity. Both nodes pull tasks from one
durable queue. The launcher never submits or cancels Slurm allocations.
Workers use [exclusive steps inside the allocation](https://slurm.schedmd.com/srun.html#OPT_exact),
so occupied resources cause startup to fail rather than evict another process.

The default SSH alias is `Vulcan`; the remote interpreter is
`/home/mmoslem3/scratch/unsloth_env/bin/python`, matching the saved Vulcan
environment. It must have NumPy and SciPy and be available on both compute nodes. Override `VULCAN_HOST`,
`VULCAN_PYTHON` (an absolute Python executable path), or `VULCAN_ROOT` (shared
scratch visible on both nodes) if needed. The launcher deploys evaluator source
automatically. No separate checkout is required on Vulcan.

Transfers reuse the Nibi persistent, batched SSH protocol. Vulcan runs the
generated program in a sandbox. The training host verifies and scores the returned
output on local CPUs. AC1 verification has a separate 30-minute limit.
A timeout marks the candidate invalid and evaluation continues. Raw outputs are
saved before scoring and retained for inspection. Transfer retries within an
active run do not repeat execution. Circle geometry exports use the verified construction.

Normal `--resume` restores the last saved training checkpoint and regenerates
its next step, discarding partial rollouts and evaluations. Change
`evaluation.vulcan` in YAML as needed: resume releases only this run's old workers
and creates fresh pools with the current evaluator code, keeping the allocations.
No separate upgrade or recovery command is needed. See the [resume behavior](README.md#resume).

Each run prints its output directory under `runs/`. The directory label is
`triout26` or `triout32`. At the end of every completed step, the run directory
is updated with the best solution found so far. The same files are also saved
inside that step's directory, for example `step00/`, preserving a copy from
each step:

- `best_code.py`: the winning program.
- `best_score.txt`: sum of radii, to 15 decimal places.
- `best_packing.csv`: x, y, radius for each circle, to 15 decimal places.
- `best_packing.json`: full-precision evaluated centers, radii, and score.

These are the saved evaluated coordinates, not a rerun of a stochastic program.
Decimal formatting does not imply 15 digits of mathematical accuracy. A run
with no valid packing cannot export geometry.

To resume an interrupted individual run on GPU 5:

```sh
AVAILABLE_GPUS=5 sh run-commands/circle_packing/hinge.sh --resume runs/<run-directory>
```

Resume retains its circle count, step target, and Vulcan endpoint from the saved
configuration. After completing a resumed C26 run, start C32 separately with
the same launcher flags used in `b200-vulcan-26-32.sh`; restarting the sequence
script intentionally creates two fresh runs.
