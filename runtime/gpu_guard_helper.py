#!/usr/bin/python3 -I
"""Install a root-owned copy; never grant sudo to a writable checkout script.

Only changes compute modes on administrator-allowlisted GPU UUIDs. It cannot
execute caller commands, change device permissions, kill jobs, or reset GPUs.
"""

from contextlib import ExitStack
import fcntl
import hashlib
import hmac
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from xml.etree import ElementTree


POLICY = Path("/etc/hierdiscover/gpu-guard.json")
STATE_DIR = Path("/run/lock/hierdiscover-gpu-guard")
NVIDIA_SMI = "/usr/bin/nvidia-smi"
PROCESS_STATUS = Path("/proc/self/status")
PROTOCOL_VERSION = 2
CAP_SYS_ADMIN = 1 << 21
MODES = {"default": 0, "exclusive thread": 1, "prohibited": 2, "exclusive process": 3}


def require_compute_mode_permission():
    """Container UID 0 alone cannot authorize NVIDIA compute-mode changes.

    Check the helper's capabilities without touching any GPU. This also runs
    during installation and startup, before spending time generating a batch.
    The driver still validates permissions on every actual mode change.
    """
    try:
        fields = dict(line.split(":", 1) for line in PROCESS_STATUS.read_text().splitlines()
                      if ":" in line)
        effective = int(fields["CapEff"].strip(), 16)
        bounding = int(fields["CapBnd"].strip(), 16)
    except (OSError, KeyError, ValueError) as exc:
        raise PermissionError("Cannot verify Linux CAP_SYS_ADMIN for the GPU guard") from exc
    if not effective & CAP_SYS_ADMIN:
        detail = (" It is also absent from the container's capability bounding set; "
                  "sudo/root and the application key cannot grant it."
                  if not bounding & CAP_SYS_ADMIN else "")
        raise PermissionError(
            "GPU guard cannot change NVIDIA compute modes: CAP_SYS_ADMIN is missing."
            + detail + " The host/container administrator must provide this capability "
            "to the helper before trimul_gpu_guard: true can work. No GPU modes were changed.")


def key_digest(key, salt):
    return hashlib.pbkdf2_hmac("sha256", key.encode(), bytes.fromhex(salt), 200_000).hex()


def authenticate(request, policy, caller_uid):
    if caller_uid != policy["uid"]:
        raise PermissionError("caller is not the configured GPU guard owner")
    key = request.get("key")
    if not isinstance(key, str) or not hmac.compare_digest(key_digest(key, policy["salt"]), policy["key_hash"]):
        raise PermissionError("invalid GPU guard authorization key")
    if request.get("action") not in ("check", "hold"):
        raise ValueError("unsupported GPU guard action")
    ids = request.get("gpu_ids")
    if (not isinstance(ids, list) or not ids or len(ids) > 64
            or any(type(gpu) is not int for gpu in ids) or len(set(ids)) != len(ids)
            or any(str(gpu) not in policy["gpus"] for gpu in ids)):
        raise PermissionError("requested GPUs are not in the configured allowlist")
    return [(gpu, policy["gpus"][str(gpu)]) for gpu in sorted(ids)]


def smi(*arguments):
    result = subprocess.run([NVIDIA_SMI, *map(str, arguments)], capture_output=True,
                            text=True, timeout=15,
                            env={"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "LC_ALL": "C"})
    if result.returncode:
        raise RuntimeError(f"nvidia-smi failed (exit {result.returncode}): "
                           f"{(result.stderr or result.stdout).strip()[:500]}")
    return result.stdout


def snapshot(device):
    gpu, = ElementTree.fromstring(smi("-q", "-x", "-i", device)).findall("gpu")
    mode = (gpu.findtext("compute_mode") or "").replace("_", " ").lower()
    if mode not in MODES:
        raise RuntimeError("GPU does not report a supported compute mode")
    processes = gpu.find("processes")
    if processes is None or (processes.text or "").strip():
        raise RuntimeError("GPU process list is unavailable")
    pids = [int(proc.findtext("pid")) for proc in processes]
    used = int(gpu.findtext("fb_memory_usage/used").split()[0])
    utilization = int(gpu.findtext("utilization/gpu_util").split()[0])
    memory_activity = int(gpu.findtext("utilization/memory_util").split()[0])
    return {"uuid": gpu.findtext("uuid"), "mode": MODES[mode], "pids": pids,
            "busy": bool(pids or used > 5 or utilization or memory_activity)}


def set_mode(uuid, mode):
    smi("-i", uuid, "-c", mode)
    if snapshot(uuid)["mode"] != mode:
        raise RuntimeError(f"GPU {uuid} did not enter requested compute mode {mode}")


def journal_path(uuid):
    return STATE_DIR / f"{uuid}.json"


def process_identity(pid):
    path = Path("/proc") / str(pid)
    try:
        fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
        return {"pid": pid, "uid": path.stat().st_uid, "start": fields[19]}
    except (OSError, IndexError):
        return None


def save_original(uuid, mode, owner=None):
    path = journal_path(uuid)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump({"uuid": uuid, "mode": mode, "owner": owner}, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def restore(uuid, *, recovery=False):
    path = journal_path(uuid)
    if not path.exists():
        return
    saved = json.loads(path.read_text())
    if saved.get("uuid") != uuid or saved.get("mode") not in MODES.values():
        raise RuntimeError("invalid GPU guard recovery journal")
    owner = saved.get("owner")
    if recovery and owner and process_identity(owner["pid"]) == owner:
        raise RuntimeError("previous evaluation coordinator is still alive; refusing to release its GPU modes")
    current = snapshot(uuid)["mode"]
    if current not in (3, saved["mode"]):
        raise RuntimeError(f"GPU {uuid} mode was changed externally; refusing to overwrite it")
    if current != saved["mode"]:
        set_mode(uuid, saved["mode"])
    path.unlink()


def lock_device(stack, uuid):
    handle = stack.enter_context((STATE_DIR / f"{uuid}.lock").open("a"))
    deadline = time.monotonic() + 30
    while True:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"another GPU guard holds {uuid}")
            time.sleep(0.1)


def wait_idle(devices):
    deadline = time.monotonic() + 30
    while True:
        busy = [uuid for _index, uuid in devices if snapshot(uuid)["busy"]]
        if not busy:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"GPUs are occupied; no jobs were killed: {busy}")
        time.sleep(0.5)


def protect(devices, action, wait_release, ready, owner=None):
    """Rollback every changed GPU, including partial acquisition failures."""
    require_compute_mode_permission()
    with ExitStack() as stack:
        for _index, uuid in sorted(devices, key=lambda device: device[1]):
            lock_device(stack, uuid)
        for index, uuid in devices:
            if snapshot(index)["uuid"] != uuid:
                raise RuntimeError(f"physical GPU {index} no longer matches the installed UUID")
            restore(uuid, recovery=True)  # Recover only an abandoned phase.
        if action == "check":
            ready()
            return
        changed = []
        try:
            wait_idle(devices)
            for _index, uuid in devices:
                previous = snapshot(uuid)["mode"]
                if previous == 2:
                    raise RuntimeError(f"GPU {uuid} was administratively prohibited")
                save_original(uuid, previous, owner)
                changed.append(uuid)
                set_mode(uuid, 3)
            wait_idle(devices)
            ready()
            wait_release()
        finally:
            errors = []
            for uuid in reversed(changed):
                try:
                    restore(uuid)
                except Exception as exc:
                    errors.append(str(exc))
            if errors:
                raise RuntimeError("could not restore GPU modes: " + "; ".join(errors))


def reply(**values):
    print(json.dumps({"protocol": PROTOCOL_VERSION, **values}), flush=True)


def main():
    if os.geteuid() != 0 or len(sys.argv) != 1:
        raise PermissionError("the installed helper requires root and takes no command arguments")
    policy_stat = POLICY.stat()
    if policy_stat.st_uid != 0 or policy_stat.st_mode & 0o077:
        raise PermissionError("GPU guard policy must be root-owned with mode 600")
    policy = json.loads(POLICY.read_text())
    request = json.loads(sys.stdin.readline(8192))
    caller_uid = int(os.environ.get("SUDO_UID", os.getuid()))
    devices = authenticate(request, policy, caller_uid)
    owner_pid = request.get("owner_pid")
    owner = process_identity(owner_pid) if type(owner_pid) is int and owner_pid > 0 else None
    if not owner or owner["uid"] != caller_uid:
        raise PermissionError("GPU guard owner PID must belong to the authenticated caller")
    STATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    state_stat = STATE_DIR.stat()
    if STATE_DIR.is_symlink() or state_stat.st_uid != 0 or state_stat.st_mode & 0o077:
        raise PermissionError("GPU guard state directory must be private and root-owned")

    def interrupted(signum, _frame):
        raise RuntimeError(f"GPU guard interrupted by signal {signum}")

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, interrupted)

    def wait_release():
        # EOF is also delivered after a killed coordinator. No credential is
        # inherited by evaluators; this private pipe owns the phase lease.
        sys.stdin.readline(8192)

    protect(devices, request["action"], wait_release, lambda: reply(ok=True, state="ready"), owner)
    if request["action"] == "hold":
        reply(ok=True, state="released")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        reply(ok=False, error=str(error))
        raise SystemExit(1)
