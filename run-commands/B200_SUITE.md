# Erdős and AHC058 on B200

From the repository root, using the training Python environment:

```sh
sh run-commands/erdos-ahc058-b200.sh --dry-run
sh run-commands/erdos-ahc058-b200.sh
```

The launcher assigns physical GPU 6 to Erdős and GPU 7 to AHC058. It reads
`configs/erdos.yaml` and `configs/ahc058.yaml` on each explicit launch, retaining
their model/hardware profiles, prompts, training/search settings, evaluation
budgets, timeouts, and interpreter. `--erdos-config` and `--ahc058-config` select
different YAMLs. The existing B200 hardware profile resolves the local model.

The shared evaluator has **200 logical CPUs exclusively for evaluation**.
Four physical CPU cores per GPU job are reserved separately. Those reservations
do not reduce the 200. The launch plan verifies that the permitted CPU set has
room for both and isolates the model cores, including their SMT siblings.
`--cpu-ids` restricts the full allowed allocation and `--model-cores-per-run`
changes the separate model reservation.

The B200 runner uses 2 GiB of host headroom, matching `B200_full_ram`, instead
of the common launcher's 128 GiB B300 default. With 1062.5 GiB available, the
planning allowances are 640 GiB for the two model jobs, 200 GiB for evaluation,
and 2 GiB for the host, leaving a 110 GiB activation-offload cap per run. These
are estimates, not measured usage or sandbox memory limits. Use
`--host-reserve-gib` to override the headroom.

Erdős evaluations acquire two exclusive CPU IDs through final scoring. AHC
compilation and individual case tasks acquire one CPU ID each from the same
allocator. A single persistent `env_cpp` Ray service runs the existing pinned
150-case evaluator. Candidate coordinators do not reserve Ray CPUs while waiting
for cases. The case scorer, compiler flags, inputs, early stopping and time limits
are unchanged.

The scheduler divides capacity according to queued and remaining estimated CPU
work. Initial estimates use YAML budgets; valid completed evaluations update
them with measured occupied CPU time. AHC can use spare evaluation CPUs while
Erdős is generating/training. New Erdős workers wait for two CPUs to become free
and never interrupt an already running candidate.

The scheduler keeps a small AHC allowance while that task is live so long Erdős
evaluations cannot occupy all 200 CPUs before AHC produces its next answer. The
allowance is derived from AHC's case budget and watchdog. With AHC058's current
2 seconds per case and 530-second watchdog, it is 2 CPUs. When AHC exits, those CPUs become
available to Erdős. Larger allocation changes take effect as active work finishes.

AHC candidate admission is bounded separately from case parallelism. At most
four candidates can be admitted, further limited by available CPUs, the YAML
candidate cap, and the 150 cases per candidate. With 200 CPUs the maximum is
three; under contention it can be lower. Remaining candidates stay in the durable
queue before their watchdog begins. Already admitted candidates get priority
for case CPUs. The per-case budget and the candidate watchdog still come directly
from the YAML. Admission headroom reduces congestion; it does not guarantee that
every generated program finishes within its configured timeout.

The YAML `local_eval_workers` values remain candidate upper bounds. They do not
reserve that many CPUs or multiply the common pool. `--cpu-budget 200` means 200
CPUs; the old `--workers` option is incompatible with this mode.

Resume each run independently:

```sh
sh run-commands/erdos-ahc058-b200.sh \
    --erdos-resume runs/ERDOS_RUN \
    --ahc058-resume runs/AHC058_RUN
```

Each run has its own supervisor, adapters, archive, logs and caches. The printed
`runs/b200-suite-...` directory holds the manifest, console logs, immutable
evaluation settings and durable shared queue. Service restarts reuse that queue
and reap old candidate processes before reusing their CPUs. Automatic trainer
restarts retain the launch snapshot; later YAML edits apply on the next explicit
launch. A task failure does not stop the other task.

Cleanup allows up to 10 seconds for killed native/Ray processes to exit and
retains their CPUs until then. A stuck process is reported with its PID and
state. Clients retain pending requests through a broker failure and allow the
existing 120-second reconnect window for the suite to restart the service.

To resume Erdős while starting a fresh AHC058 run, pass only `--erdos-resume`.
Each resume directory must match its selected problem; an AHC039 run cannot
be resumed as AHC058.

The earlier `erdos-ahc039-b200.sh` runner remains available with its AHC039 YAML
and `--ahc039-resume` option. Each suite supports one AHC problem at a time.
The existing AC1/AC2 B300 launchers retain their fixed two-CPU FIFO mode.
