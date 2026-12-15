# TriMul evaluation on shared GPUs

## Restricted B200 container

From the checkout with the training environment active, run

```bash
sh run-commands/trimul/hinge.sh --trimul-gpu-guard monitor --resume runs/trimul-hinge-1215-1100-triout1
```

Omit `--resume` and its directory for a new run. The command line overrides
the saved guard setting for this launch, including all supervisor restarts.
You can also set `trimul_gpu_guard: monitor` in the launch YAML. This mode
uses `nvidia-ml-py` in the training environment. It requires no installation
of the privileged helper and makes no device or driver changes.

When the trainer and vLLM exit, the coordinator takes advisory locks on all
evaluation GPUs. Each worker checks its GPU every 0.5 seconds before each
attempt. The checked-in preset enables cleanup after ten consecutive checks
of the same interfering process, approximately five seconds. The normal kernel
timeout starts with each attempt and excludes time spent waiting and cleaning up.
The other GPU's worker can continue.

The preset contains

```yaml
trimul_gpu_guard: monitor
trimul_gpu_guard_terminate_after_checks: 10
trimul_gpu_guard_owned_roots:
  - /root/nas/Mohammad
```

After the tenth check, cleanup sends `SIGTERM` to a persistent interfering
process. It waits up to three seconds, then sends `SIGKILL` if necessary. It
waits for the GPU to become idle before benchmarking again. A process that
releases the GPU before the final check is left running. Counts reset when a
process disappears or its PID is reused.

If a terminated worker is replaced under the same launcher and the replacement
survives another ten checks, cleanup also terminates that launcher. It follows
the attributable job lineage up to the highest launcher previously observed
owning a terminated GPU worker. This can stop the offending job's other work.
Login shells, terminal servers, system services, PID 1, the TriMul coordinator,
its ancestors and all of its evaluator descendants remain protected.

The same Unix account and a working directory or absolute command argument
under an ownership root identify a job. The interpreter path alone does not
count as ownership evidence. An attributable launcher can identify
a child working in a temporary directory. Directory matching supplements the
shared root UID. Change the root list if your personal projects live elsewhere.
Cleanup prefers Linux pidfds, using the C library when Python's build omits
the wrappers. If pidfds are unavailable, it uses ordinary process signals
through `psutil`, retaining the original PID and creation time and checking
them again before each signal. This fallback has a small race between the
identity check and signal delivery. The selected mechanism is printed when
evaluation starts. Missing Python pidfd wrappers do not block startup or
disable the ten-check cleanup policy. No Python upgrade is required for this fix.
Cleanup sends individual process signals and never signals an entire process group.
It only operates on this phase's evaluation GPUs, currently 6 and 7 in
`hinge.sh`, and stops with the evaluation phase. Startup preflight only probes
its own process handle using signal 0, which delivers no signal. Setting the
check count to `0` restores monitoring with indefinite
waiting and no interference termination. The settings are ignored outside
monitor mode.

An unattributed or protected persistent process, insufficient permissions, or
a process surviving `SIGKILL` stops evaluation with a diagnostic and leaves
the saved batch available for resume. GPU activity with no reported process
continues to wait because there is no PID to terminate. No GPU reset is used.

The coordinator samples NVIDIA compute, graphics and MPS processes every
50 ms and again before accepting a result. It identifies the benchmark and
its subprocesses by Linux session ID and pins them to the monitored GPU UUID.
A foreign or unidentifiable GPU process causes the coordinator to stop only
its own evaluator, discard that attempt and retry the same program on that GPU.
An evaluator PID already verified during this attempt may remain briefly in
NVML after its process exits. That normal exit preserves the result. Every
live PID still has its session checked on every sample. Verification history
is cleared when a PID leaves NVML's list and at the end of each attempt.
A process that exits before its first successful ownership check still causes
a retry. Permission failures and live processes in a different session also
cause retries, with distinct log messages identifying the reason.
An unavailable monitor blocks scoring. The guard never retries based on how
fast a kernel ran. Ordinary code failures and timeouts retain their original
meaning. Both rollout scores and the ten reporting trials follow these rules.
The rollout metadata and individual reporting trials record guard mode,
device, UUID, polling period, retry count and idle wait time. When cleanup is
enabled, they also record the check threshold and counts of terminated
processes and launchers. Cleanup time is excluded from benchmark timing.

Monitoring and cleanup cannot prevent a job from starting on a GPU. Jobs
outside the advisory lock can still start, and activity between samples can be missed. For
exclusive use by one account, obtain a dedicated GPU allocation from the host.

## NVIDIA exclusive-process mode

Setting `trimul_gpu_guard: true` selects exclusive-process mode. This is also
selected by `--trimul-gpu-guard exclusive`. It requires the privileged helper and never
falls back to monitoring automatically.

The helper also needs Linux `CAP_SYS_ADMIN` to change NVIDIA compute modes.
UID 0 inside a restricted container is insufficient. Installation and startup
check this capability. The shared B200 container lacks it.

The host/container administrator must provide this capability to the helper's
environment. A sudo password, the application key, or reinstalling the helper
alone cannot add a capability excluded from the container's bounding set.
The guard does not try to grant itself privileges or use a Docker socket.

One-time installation on the GPU server, using the Unix account that actually
runs TriMul (the inspected B200 run was launched as `root`):

```bash
sudo python3 run-commands/trimul/install-gpu-guard.py --user root --gpus 6,7
```

Use `--user mhm` instead if launching the experiment as `mhm`. The supplied
application key is `123456`, as requested. It is written to that account's
`~/.config/hierdiscover/gpu-guard.key` with mode 600. It is not the machine's
root/sudo password. The root policy contains a salted hash, an allowed UID, and
the UUIDs corresponding to the selected physical GPUs. No key enters run YAML,
run artifacts, process arguments, or benchmark environment variables.

The installer copies a standalone, root-owned helper to
`/usr/local/libexec/hierdiscover-gpu-guard` and installs a sudo rule for that
helper only. It cannot run arbitrary commands, reset GPUs, or kill other jobs.
Use `--replace` when updating an existing installation. Never grant sudo access
to the helper inside the writable repository. The client rejects old helper
versions that do not perform the capability check, so syncing only the checkout
is insufficient when protection is enabled.

Every evaluation phase automatically:

1. Waits for the trainer and vLLM to exit, as before.
2. Authenticates to the helper and acquires its GPU leases.
3. Checks for idle GPUs, saves their existing modes, and enables
   `EXCLUSIVE_PROCESS` on the allowlisted devices.
4. Runs all rollout benchmarks and all ten reporting trials with the existing
   fresh subprocess evaluator. The helper opens no CUDA context and uses no MPS.
5. Restores the exact previous modes before marking the evaluation complete and
   allowing vLLM/training to reload.

Exceptions release protection as well. If the evaluator is killed, its private
pipe closes and the independently running helper restores the modes. If the
helper itself is killed, its journal is recovered by the next startup check.
Failed restoration blocks normal continuation. There is no password prompt at
each phase. Older pending batches without the new setting automatically use an
installed helper; an explicit `trimul_gpu_guard: false` disables it.

## Resuming after a guard failure

Ordinary `--resume RUN_DIRECTORY` preserves TriMul's saved evaluation batch,
including generated programs and reference log probabilities. It resumes the
evaluation before reloading models. The CLI or launch YAML guard mode and the
launch YAML cleanup settings replace those settings in the pending handoff. Saved search, reward,
and benchmark settings remain intact.

If the administrator cannot supply the required permission, explicitly setting
`trimul_gpu_guard: false` permits the previous evaluation path: model processes
still exit, GPU idle checks and advisory leases still run, and reporting still
uses both GPUs. This does **not** provide driver-enforced exclusive mode. The
code never selects that weaker protection automatically.

## What exclusive-process mode guarantees

NVIDIA exclusive-process mode rejects a second CUDA context while a benchmark
owns the GPU. It is **not user-exclusive device access**: another process can
acquire a GPU between fresh benchmark processes, MPS can multiplex clients, and
host root can override the mode. The key authorizes the mode-management helper;
CUDA itself does not implement password-protected GPU access.

For a complete reservation across those gaps, an administrator must restrict
GPU device access to this account/container outside the shared root environment.
The repository guard does not change device ACLs or other users' containers.

Reference: <https://docs.nvidia.com/deploy/nvidia-smi/> (compute mode).
Monitoring uses [NVIDIA's NVML device queries](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html).
NVIDIA's container sample documents the capability requirement:
<https://gitlab.com/nvidia/container-images/samples/-/blob/main/mps/docker-compose.yml>.
