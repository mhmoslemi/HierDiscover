"""GPU mode changes must be authenticated, scoped, and reliably reversible."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from runtime import gpu_eval_guard as client
from runtime import gpu_guard_helper as helper


@pytest.fixture
def gpu_backend(tmp_path, monkeypatch):
    modes = {"GPU-six": 0, "GPU-seven": 0}
    mapping = {6: "GPU-six", 7: "GPU-seven"}
    events = []
    monkeypatch.setattr(helper, "STATE_DIR", tmp_path)
    monkeypatch.setattr(helper, "require_compute_mode_permission", lambda: None)

    def snapshot(device):
        uuid = mapping.get(device, device)
        return {"uuid": uuid, "mode": modes[uuid], "pids": [], "busy": False}

    def set_mode(uuid, mode):
        events.append((uuid, mode))
        modes[uuid] = mode

    monkeypatch.setattr(helper, "snapshot", snapshot)
    monkeypatch.setattr(helper, "set_mode", set_mode)
    return modes, events, [(6, "GPU-six"), (7, "GPU-seven")]


@pytest.mark.parametrize("action", ["check", "hold"])
def test_b200_container_root_without_sys_admin_fails_before_any_gpu_access(tmp_path, monkeypatch, action):
    status = tmp_path / "status"
    # Actual masks read from B200's root process, including its bounding set.
    status.write_text("Uid:\t0\t0\t0\t0\nCapEff:\t00000000a80425fb\nCapBnd:\t00000000a80425fb\n")
    monkeypatch.setattr(helper, "PROCESS_STATUS", status)
    monkeypatch.setattr(helper, "STATE_DIR", tmp_path / "not-created")
    monkeypatch.setattr(helper, "smi", lambda *args: pytest.fail("must not touch GPUs"))
    with pytest.raises(PermissionError, match="CAP_SYS_ADMIN.*bounding set"):
        helper.protect([(6, "GPU-six"), (7, "GPU-seven")], action,
                       lambda: pytest.fail("must not evaluate"),
                       lambda: pytest.fail("must not confirm readiness"))
    assert not helper.STATE_DIR.exists()


@pytest.mark.parametrize("effective,bounding,allowed", [
    (0xA82425FB, 0xA82425FB, True),
    (0xA80425FB, 0xA82425FB, False),
])
def test_permission_check_requires_effective_capability(tmp_path, monkeypatch, effective, bounding, allowed):
    status = tmp_path / "status"
    status.write_text(f"CapEff:\t{effective:x}\nCapBnd:\t{bounding:x}\n")
    monkeypatch.setattr(helper, "PROCESS_STATUS", status)
    if allowed:
        helper.require_compute_mode_permission()
    else:
        with pytest.raises(PermissionError, match="CAP_SYS_ADMIN"):
            helper.require_compute_mode_permission()


@pytest.mark.parametrize("content", [None, "", "CapEff: invalid\nCapBnd: 0\n"])
def test_unreadable_or_invalid_capabilities_cannot_pass_preflight(tmp_path, monkeypatch, content):
    status = tmp_path / "status"
    if content is not None:
        status.write_text(content)
    monkeypatch.setattr(helper, "PROCESS_STATUS", status)
    with pytest.raises(PermissionError, match="Cannot verify"):
        helper.require_compute_mode_permission()


def test_installer_rejects_restricted_root_before_gpu_access_or_installation():
    script = '''
import os, runpy, subprocess, sys
from pathlib import Path
os.geteuid = lambda: 0
read_text = Path.read_text
def read_status(path, *args, **kwargs):
    if str(path) == '/proc/self/status':
        return 'CapEff: a80425fb\\nCapBnd: a80425fb\\n'
    return read_text(path, *args, **kwargs)
Path.read_text = read_status
def unexpected_command(*args, **kwargs):
    raise AssertionError('Installer must reject missing capabilities before any command')
subprocess.run = unexpected_command
sys.argv = ['run-commands/trimul/install-gpu-guard.py', '--user', 'root', '--gpus', '6,7']
runpy.run_path(sys.argv[0], run_name='__main__')
'''
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 2
    assert "CAP_SYS_ADMIN is missing" in result.stderr
    assert "Traceback" not in result.stderr


def test_authorization_requires_key_owner_and_allowlisted_devices():
    salt = "01" * 16
    policy = {"uid": 1001, "salt": salt, "key_hash": helper.key_digest("123456", salt),
              "gpus": {"6": "GPU-six", "7": "GPU-seven"}}
    request = {"action": "hold", "gpu_ids": [7, 6], "key": "123456"}
    assert helper.authenticate(request, policy, 1001) == [(6, "GPU-six"), (7, "GPU-seven")]
    for bad, uid in [({**request, "key": "wrong"}, 1001), (request, 1002),
                     ({**request, "gpu_ids": [0]}, 1001),
                     ({**request, "gpu_ids": [6, 6]}, 1001),
                     ({**request, "action": "run-arbitrary-command"}, 1001)]:
        with pytest.raises((PermissionError, ValueError)):
            helper.authenticate(bad, policy, uid)


@pytest.mark.parametrize("original_seven", [0, 3])
def test_phase_holds_both_gpus_then_restores_exact_original_modes(gpu_backend, original_seven):
    modes, events, devices = gpu_backend
    modes["GPU-seven"] = original_seven

    def protected():
        assert list(modes.values()) == [3, 3]
        assert all(helper.journal_path(uuid).is_file() for _index, uuid in devices)

    helper.protect(devices, "hold", protected, protected)
    assert modes == {"GPU-six": 0, "GPU-seven": original_seven}
    assert not list(helper.STATE_DIR.glob("*.json"))


def test_partial_acquisition_failure_rolls_back_first_gpu(gpu_backend, monkeypatch):
    modes, events, devices = gpu_backend
    original_set = helper.set_mode

    def fail_second(uuid, mode):
        if uuid == "GPU-seven" and mode == 3:
            raise RuntimeError("cannot set second GPU")
        original_set(uuid, mode)

    monkeypatch.setattr(helper, "set_mode", fail_second)
    with pytest.raises(RuntimeError, match="second GPU"):
        helper.protect(devices, "hold", lambda: pytest.fail("must not evaluate"),
                       lambda: pytest.fail("must not report ready"))
    assert modes == {"GPU-six": 0, "GPU-seven": 0}
    assert not list(helper.STATE_DIR.glob("*.json"))


def test_evaluation_failure_still_restores_modes(gpu_backend):
    modes, events, devices = gpu_backend

    def fail():
        raise RuntimeError("evaluation died")

    with pytest.raises(RuntimeError, match="evaluation died"):
        helper.protect(devices, "hold", fail, lambda: None)
    assert list(modes.values()) == [0, 0]


def test_restore_failure_keeps_journal_and_next_startup_recovers(gpu_backend, monkeypatch):
    modes, events, devices = gpu_backend
    original_set = helper.set_mode

    def fail_restore(uuid, mode):
        if uuid == "GPU-six" and mode == 0:
            raise RuntimeError("driver unavailable")
        original_set(uuid, mode)

    monkeypatch.setattr(helper, "set_mode", fail_restore)
    with pytest.raises(RuntimeError, match="could not restore"):
        helper.protect(devices, "hold", lambda: None, lambda: None)
    assert modes == {"GPU-six": 3, "GPU-seven": 0}
    assert helper.journal_path("GPU-six").exists()
    monkeypatch.setattr(helper, "set_mode", original_set)
    helper.protect(devices, "check", lambda: pytest.fail("check must not hold"), lambda: None)
    assert list(modes.values()) == [0, 0]
    assert not list(helper.STATE_DIR.glob("*.json"))


def test_recovery_will_not_release_another_live_coordinator(gpu_backend, monkeypatch):
    modes, events, devices = gpu_backend
    owner = {"pid": 123, "uid": 1001, "start": "456"}
    helper.save_original("GPU-six", 0, owner)
    modes["GPU-six"] = 3
    monkeypatch.setattr(helper, "process_identity", lambda pid: owner)
    with pytest.raises(RuntimeError, match="still alive"):
        helper.protect(devices, "check", lambda: None, lambda: None)
    assert modes["GPU-six"] == 3


def test_uuid_reassignment_is_rejected_before_changing_any_mode(gpu_backend):
    modes, events, _devices = gpu_backend
    with pytest.raises(RuntimeError, match="no longer matches"):
        helper.protect([(6, "GPU-seven")], "hold", lambda: None, lambda: None)
    assert not events


def test_administratively_prohibited_gpu_is_not_enabled(gpu_backend):
    modes, events, devices = gpu_backend
    modes["GPU-seven"] = 2
    with pytest.raises(RuntimeError, match="administratively prohibited"):
        helper.protect(devices, "hold", lambda: None, lambda: None)
    assert modes == {"GPU-six": 0, "GPU-seven": 2}


def test_xml_mode_accepts_nvidia_underscore_spelling(monkeypatch):
    xml = """<nvidia_smi_log><gpu><uuid>GPU-six</uuid><compute_mode>Exclusive_Process</compute_mode>
    <processes/><fb_memory_usage><used>5 MiB</used></fb_memory_usage>
    <utilization><gpu_util>0 %</gpu_util><memory_util>0 %</memory_util></utilization>
    </gpu></nvidia_smi_log>"""
    monkeypatch.setattr(helper, "smi", lambda *args: xml)
    assert helper.snapshot(6) == {"uuid": "GPU-six", "mode": 3, "busy": False, "pids": []}


@pytest.mark.parametrize("fail_evaluation", [False, True])
def test_client_private_pipe_releases_helper_after_success_or_failure(tmp_path, monkeypatch, fail_evaluation):
    state = tmp_path / "state"
    script = """
import json, sys
from pathlib import Path
request = json.loads(sys.stdin.readline())
assert request['key'] == '123456' and request['gpu_ids'] == [6, 7]
state = Path(sys.argv[1])
state.write_text('held')
print(json.dumps({'ok': True, 'protocol': 2}), flush=True)
assert sys.stdin.read() == ''
state.write_text('restored')
print(json.dumps({'ok': True, 'protocol': 2}), flush=True)
"""
    monkeypatch.setattr(client, "_credentials", lambda: ([sys.executable, "-u", "-c", script, str(state)], "123456"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    def evaluate():
        with client.evaluation_gpu_guard({"trimul_gpu_guard": True}, [6, 7]):
            assert state.read_text() == "held"
            if fail_evaluation:
                raise ValueError("simulated evaluation failure")

    if fail_evaluation:
        with pytest.raises(ValueError, match="simulated evaluation failure"):
            evaluate()
    else:
        evaluate()
    assert state.read_text() == "restored"


def test_required_missing_installation_is_not_silently_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(client, "HELPER", tmp_path / "missing")
    with pytest.raises(RuntimeError, match="not installed"):
        client.preflight_gpu_guard({"trimul_gpu_guard": True}, [6, 7])


@pytest.mark.parametrize("response, message", [
    ({"ok": True, "state": "ready"}, "outdated"),
    ({"ok": False, "protocol": 2, "error": "CAP_SYS_ADMIN is missing"}, "CAP_SYS_ADMIN"),
])
def test_startup_rejects_old_helper_or_missing_permissions(monkeypatch, response, message):
    script = "import sys; sys.stdin.readline(); print(sys.argv[1], flush=True)"
    monkeypatch.setattr(client, "_credentials", lambda: (
        [sys.executable, "-c", script, json.dumps(response)], "123456"))
    with pytest.raises(RuntimeError, match=message):
        client.preflight_gpu_guard({"trimul_gpu_guard": True}, [6, 7])


def test_helper_reports_permission_aware_protocol(capsys):
    helper.reply(ok=True, state="ready")
    assert json.loads(capsys.readouterr().out) == {
        "ok": True, "state": "ready", "protocol": client.PROTOCOL_VERSION}


def test_killed_coordinator_closes_lease_pipe_and_independent_helper_restores(tmp_path):
    state = tmp_path / "state"
    script = tmp_path / "coordinator.py"
    script.write_text('''
import sys, time
from pathlib import Path
from runtime import gpu_eval_guard as client
helper = """
import json, sys
from pathlib import Path
request = json.loads(sys.stdin.readline())
state = Path(sys.argv[1])
state.write_text('held')
print(json.dumps({'ok': True, 'protocol': 2}), flush=True)
sys.stdin.read()
state.write_text('restored')
print(json.dumps({'ok': True, 'protocol': 2}), flush=True)
"""
client._credentials = lambda: ([sys.executable, '-u', '-c', helper, sys.argv[1]], '123456')
with client.evaluation_gpu_guard({'trimul_gpu_guard': True}, [6, 7]):
    Path(sys.argv[1] + '.ready').write_text('ready')
    time.sleep(60)
''')
    process = subprocess.Popen([sys.executable, str(script), str(state)],
                               env=dict(os.environ, PYTHONPATH=str(Path.cwd()), CUDA_VISIBLE_DEVICES=""),
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 5
        while not Path(str(state) + ".ready").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert Path(str(state) + ".ready").exists()
        assert state.read_text() == "held"
        process.kill()
        process.wait(timeout=5)
        deadline = time.monotonic() + 5
        while state.read_text() != "restored" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert state.read_text() == "restored"
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


def test_guard_config_accepts_explicit_monitor_and_booleans_only_on_trimul():
    import yaml
    from config_validation import validate_problem_config

    data = yaml.safe_load(Path("configs/gpu_mode_trimul.yaml").read_text())
    validate_problem_config(data, require_complete=True)
    for mode in (True, False, "monitor"):
        validate_problem_config({**data, "trimul_gpu_guard": mode}, require_complete=True)
    for change in [{"trimul_gpu_guard": "false"}, {"trimul_gpu_guard": 1},
                   {"problem_type": "mla_decode_nvidia"}]:
        with pytest.raises(ValueError, match="trimul_gpu_guard"):
            validate_problem_config({**data, **change}, require_complete=True)
