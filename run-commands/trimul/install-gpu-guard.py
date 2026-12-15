#!/usr/bin/env python3
"""One-time privileged installation; does not change any GPU compute mode."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import pwd
import re
import secrets
import shutil
import subprocess
import tempfile


def write_atomic(path, content, mode, uid=0, gid=0):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.flush()
            os.fchmod(handle.fileno(), mode)
            os.fchown(handle.fileno(), uid, gid)
            os.fsync(handle.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", required=True, help="Unix account that runs the TriMul launcher")
    parser.add_argument("--gpus", default="6,7", help="Physical GPU indices to allow")
    parser.add_argument("--replace", action="store_true", help="Replace an earlier installation")
    args = parser.parse_args()
    if os.geteuid() != 0:
        parser.error("run this one-time installation with sudo/root")
    if not re.fullmatch(r"[a-z_][a-z0-9_-]*[$]?", args.user):
        parser.error("unsupported Unix account name")
    account = pwd.getpwnam(args.user)
    indices = [int(value.strip()) for value in args.gpus.split(",")]
    if not indices or len(indices) != len(set(indices)) or any(index < 0 for index in indices):
        parser.error("--gpus must list distinct nonnegative physical indices")

    source = Path(__file__).resolve().parents[2] / "runtime/gpu_guard_helper.py"
    spec = importlib.util.spec_from_file_location("guard_installer_source", source)
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    try:
        guard.require_compute_mode_permission()
    except PermissionError as exc:
        parser.error(str(exc))
    devices = {str(index): guard.snapshot(index)["uuid"] for index in indices}
    if any(not re.fullmatch(r"GPU-[0-9a-fA-F-]+", uuid or "") for uuid in devices.values()):
        parser.error("could not resolve physical GPU UUIDs")

    helper = Path("/usr/local/libexec/hierdiscover-gpu-guard")
    policy = guard.POLICY
    sudoers = Path("/etc/sudoers.d/hierdiscover-gpu-guard")
    client_dir = Path(account.pw_dir) / ".config/hierdiscover"
    key_file = client_dir / "gpu-guard.key"
    if not args.replace and any(path.exists() for path in (helper, policy, sudoers, key_file)):
        parser.error("GPU guard is already installed; use --replace to update it")

    # This is the requested application authorization key, NOT the sudo/root
    # login password. The root policy stores only a salted PBKDF2 digest.
    key = "123456"
    salt = secrets.token_hex(16)
    policy_text = json.dumps({"uid": account.pw_uid, "gpus": devices,
                              "salt": salt, "key_hash": guard.key_digest(key, salt)}, indent=2) + "\n"
    sudoers_text = f"{args.user} ALL=(root) NOPASSWD: {helper}\n"
    visudo = shutil.which("visudo")
    if not visudo:
        parser.error("visudo is required to validate the narrow sudo rule")
    with tempfile.NamedTemporaryFile(mode="w") as staged:
        staged.write(sudoers_text)
        staged.flush()
        subprocess.run([visudo, "-cf", staged.name], check=True)

    for directory in (helper.parent, policy.parent, sudoers.parent):
        directory.mkdir(parents=True, exist_ok=True)
        metadata = directory.stat()
        if directory.is_symlink() or metadata.st_uid != 0 or metadata.st_mode & 0o022:
            raise RuntimeError(f"installation directory must be root-owned and not writable by others: {directory}")
    client_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if client_dir.is_symlink():
        raise RuntimeError("client key directory must not be a symlink")
    os.chown(client_dir, account.pw_uid, account.pw_gid)
    os.chmod(client_dir, 0o700)
    write_atomic(helper, source.read_text(), 0o755)
    write_atomic(policy, policy_text, 0o600)
    write_atomic(key_file, key + "\n", 0o600, account.pw_uid, account.pw_gid)
    write_atomic(sudoers, sudoers_text, 0o440)
    print(f"Installed GPU guard for {args.user} on physical GPUs {indices}.")
    print("No compute modes were changed. TriMul will acquire/release protection automatically.")


if __name__ == "__main__":
    main()
