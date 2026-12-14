"""Shared trainer crash recovery retains durable candidates and run identity."""

from pathlib import Path
import signal

import pytest

from runtime import run_supervisor


@pytest.mark.parametrize("arguments,expected", [
    (["--evaluation-backend", "shared"], True),
    (["--evaluation-backend=shared"], True),
    (["--evaluation-backend", "local"], False),
    ([], False),
    (["--evaluation-backend=shared", "--evaluation-backend", "local"], False),
    (["--evaluation-backend", "local", "--evaluation-backend=shared"], True),
])
def test_shared_backend_detection_follows_last_cli_value(arguments, expected):
    assert run_supervisor._uses_shared_evaluation(["python", "orchestrator.py", *arguments]) is expected


@pytest.mark.parametrize("backend,expected", [
    (["--evaluation-backend", "shared"], "1"),
    (["--evaluation-backend=shared"], "1"),
    (["--evaluation-backend", "local"], "0"),
    (["--evaluation-backend", "nibi"], "0"),
])
@pytest.mark.parametrize("killed_code", [-signal.SIGKILL, 128 + signal.SIGKILL])
@pytest.mark.parametrize("manual_resume", [False, True])
def test_killed_shared_trainer_reconnects_without_resetting_step(
        monkeypatch, tmp_path, backend, expected, killed_code, manual_resume):
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text("{}")
    launches = []

    class Child:
        def __init__(self, command, *, env, start_new_session):
            assert start_new_session
            self.index = len(launches)
            launches.append((list(command), dict(env)))
            self.pid = 12340 + self.index

        def wait(self):
            Path(launches[self.index][1]["TTT_SUPERVISOR_RUN_FILE"]).write_text(str(run))
            return killed_code if self.index == 0 else 0

    monkeypatch.setattr(run_supervisor.subprocess, "Popen", Child)
    monkeypatch.setattr(run_supervisor.time, "sleep", lambda _: None)
    command = ["python", "orchestrator.py", *backend]
    if manual_resume:
        command += ["--resume", str(run)]
    assert run_supervisor.supervise(command) == 0
    assert len(launches) == 2
    # A user starts a new launch (including explicit resume) with normal
    # checkpoint restart semantics; only its automatic retry reconnects.
    assert launches[0][1]["TTT_SUPERVISOR_CONTINUE_STEP"] == "0"
    assert launches[1][1]["TTT_SUPERVISOR_CONTINUE_STEP"] == expected
    assert launches[1][0].count("--resume") == 1
    assert launches[1][0][-2:] == ["--resume", str(run)]
    assert (launches[0][1]["TTT_SUPERVISOR_CONFIG_SNAPSHOT"]
            == launches[1][1]["TTT_SUPERVISOR_CONFIG_SNAPSHOT"])


def test_stop_signals_only_the_owned_child_and_prevents_restart(monkeypatch):
    handlers = {}
    signals = []
    launches = []

    def install(signum, handler):
        previous = handlers.get(signum, signal.SIG_DFL)
        handlers[signum] = handler
        return previous

    class Child:
        pid = 12345

        def __init__(self, command, **options):
            launches.append(command)

        def poll(self):
            return None

        def wait(self):
            handlers[signal.SIGTERM](signal.SIGTERM, None)
            return -signal.SIGTERM

    monkeypatch.setattr(run_supervisor.signal, "signal", install)
    monkeypatch.setattr(run_supervisor.os, "killpg", lambda pid, signum: signals.append((pid, signum)))
    monkeypatch.setattr(run_supervisor.subprocess, "Popen", Child)
    assert run_supervisor.supervise(["python", "orchestrator.py", "--evaluation-backend=shared"]) == -signal.SIGTERM
    assert signals == [(12345, signal.SIGTERM)]
    assert len(launches) == 1
