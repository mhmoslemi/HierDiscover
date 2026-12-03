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

SSH/Slurm failures raise infrastructure errors instead of producing zero rewards.
Interrupting the run or closing its SSH connection cancels its own steps, including
queued work. Cleanup never cancels the user's allocation or another run's steps.
Expired allocations require a new job ID in the launch YAML.
