# Automatic TriMul evaluation guard

The TriMul preset enables `trimul_gpu_guard: true`. Startup checks the installed
helper and authorization before loading the model. Missing setup is an error;
the run does not silently continue with protection disabled.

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
to the helper inside the writable repository.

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

## What this guarantees

NVIDIA exclusive-process mode rejects a second CUDA context while a benchmark
owns the GPU. It is **not user-exclusive device access**: another process can
acquire a GPU between fresh benchmark processes, MPS can multiplex clients, and
host root can override the mode. The key authorizes the mode-management helper;
CUDA itself does not implement password-protected GPU access.

For a complete reservation across those gaps, an administrator must restrict
GPU device access to this account/container outside the shared root environment.
The repository guard does not change device ACLs or other users' containers.

Reference: <https://docs.nvidia.com/deploy/nvidia-smi/> (compute mode).
