"""TriMul evaluation guards. Monitoring is an explicit alternative to exclusive mode.

The installed root helper changes only its allowlisted GPUs. No sudo password
or authorization key is saved in run configs, logs, or child environments.
Exclusive-process mode prevents concurrent CUDA contexts, not host-root access
or another job acquiring an idle GPU between benchmark subprocesses.
"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import select
import stat
import subprocess


HELPER = Path("/usr/local/libexec/hierdiscover-gpu-guard")
KEY_FILE = Path("~/.config/hierdiscover/gpu-guard.key")
PROTOCOL_VERSION = 2


def _credentials():
    if not HELPER.is_file():
        raise RuntimeError(
            "TriMul GPU guard is enabled but its privileged helper is not installed. "
            "Run the one-time run-commands/trimul/install-gpu-guard.py installer first.")
    mode = HELPER.stat()
    if mode.st_uid != 0 or stat.S_IMODE(mode.st_mode) & 0o022:
        raise RuntimeError("TriMul GPU guard helper must be root-owned and not group/world writable")
    path = KEY_FILE.expanduser()
    try:
        mode = path.stat()
        if not stat.S_ISREG(mode.st_mode) or stat.S_IMODE(mode.st_mode) & 0o077:
            raise RuntimeError(f"TriMul GPU guard key must be a private file (mode 600): {path}")
        key = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise RuntimeError(f"TriMul GPU guard key is unavailable: {path}") from exc
    if not key:
        raise RuntimeError("TriMul GPU guard key is empty")
    command = [str(HELPER)] if os.geteuid() == 0 else ["sudo", "-n", str(HELPER)]
    return command, key


def _reply(process, timeout=90):
    ready, _, _ = select.select([process.stdout], [], [], timeout)
    if not ready:
        raise RuntimeError("TriMul GPU guard did not respond; evaluation remains blocked")
    line = process.stdout.readline(8192)
    try:
        response = json.loads(line)
    except (ValueError, TypeError) as exc:
        raise RuntimeError("TriMul GPU guard exited without confirming GPU protection") from exc
    if not response.get("ok"):
        raise RuntimeError(f"TriMul GPU guard: {response.get('error', 'request rejected')}")
    if response.get("protocol") != PROTOCOL_VERSION:
        raise RuntimeError(
            "TriMul GPU guard helper is outdated and has not verified compute-mode permissions. "
            "Re-run run-commands/trimul/install-gpu-guard.py with --replace for the run's Unix user.")
    return response


def _start(gpu_ids, action):
    command, key = _credentials()
    # stderr is deliberately not captured into run artifacts: sudo may describe
    # authentication failures, but the key is sent only over the private pipe.
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               text=True, start_new_session=True)
    try:
        process.stdin.write(json.dumps({"action": action, "gpu_ids": list(gpu_ids),
                                        "key": key, "owner_pid": os.getpid()}) + "\n")
        process.stdin.flush()
    except BaseException:
        process.stdin.close()
        process.wait(timeout=90)
        process.stdout.close()
        raise
    return process


def preflight_gpu_guard(cfg, gpu_ids):
    """Check authorization and recover stale modes before loading any models."""
    if cfg.get("trimul_gpu_guard") == "monitor":
        from runtime.gpu_cleanup import cleanup_settings
        from runtime.gpu_monitor import monitored_gpus
        checks, roots = cleanup_settings(cfg)
        with monitored_gpus(gpu_ids, terminate_after_checks=checks, owned_roots=roots):
            return
    if not cfg.get("trimul_gpu_guard", HELPER.is_file()):
        return
    process = _start(gpu_ids, "check")
    process.stdin.close()
    try:
        _reply(process)
        if process.wait(timeout=90):
            raise RuntimeError("TriMul GPU guard preflight failed")
    finally:
        try:
            process.wait(timeout=90)
        finally:
            process.stdout.close()


@contextmanager
def evaluation_gpu_guard(cfg, gpu_ids):
    """Keep the helper alive through every rollout and reporting evaluation."""
    if not cfg.get("trimul_gpu_guard", HELPER.is_file()):
        yield
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("TriMul GPU guard requires the model-free evaluation coordinator")
    if cfg.get("trimul_gpu_guard") == "monitor":
        from runtime.gpu_cleanup import cleanup_settings
        from runtime.gpu_monitor import monitored_gpus
        checks, roots = cleanup_settings(cfg)
        with monitored_gpus(gpu_ids, reserve=True,
                            lease_timeout_s=cfg.get("gpu_lease_timeout_s", 0),
                            terminate_after_checks=checks, owned_roots=roots) as monitors:
            yield monitors
        return
    process = _start(gpu_ids, "hold")
    acquired = False
    try:
        _reply(process)
        acquired = True
        print(f"[gpu-guard] exclusive-process mode acquired on physical GPUs {list(gpu_ids)}", flush=True)
        yield
    finally:
        # EOF releases the lease even if this coordinator is killed. The helper
        # runs in its own session and restores journaled modes before exiting.
        process.stdin.close()
        try:
            if acquired:
                _reply(process)
            returncode = process.wait(timeout=90)
            if acquired and returncode:
                raise RuntimeError("TriMul GPU guard could not restore prior compute modes")
        finally:
            process.stdout.close()
        if acquired:
            print("[gpu-guard] previous GPU compute modes restored; models may reload", flush=True)
