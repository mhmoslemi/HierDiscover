"""Shared evaluation is selected per launch; task YAMLs remain authoritative."""

import json
import os
from pathlib import Path
import sys

import pytest
import yaml

from runtime import configuration, gpu_runtime
from runtime.evaluation_config import configure_evaluation


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def configure(monkeypatch, tmp_path):
    monkeypatch.setenv("AVAILABLE_GPUS", "0,1")
    monkeypatch.delenv("TTT_SUPERVISOR_CONFIG_SNAPSHOT", raising=False)
    monkeypatch.delenv("TTT_LOCAL_EVAL_CPU_IDS", raising=False)
    monkeypatch.delenv("TTT_LAUNCH_ADVANTAGE_DEFAULT", raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(64)), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda *_: None, raising=False)
    monkeypatch.setattr(gpu_runtime, "query_gpu_memory", lambda: {})

    def load(path, *arguments):
        monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--config", str(path), *arguments])
        return configuration.load_config()

    return load


def write_config(tmp_path, name="ac2", **changes):
    values = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
    values.update(changes)
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(values))
    return path


@pytest.mark.parametrize("name,timeout", [("ac1", 1151), ("ac2", 1663), ("hadamard", 611)])
def test_shared_uses_current_task_settings_and_only_service_workers(configure, tmp_path, name, timeout):
    path = write_config(tmp_path, name, sandbox_timeout_s=timeout, eval_cpus=4,
                        local_eval_workers=123, groups_per_step=7, learning_rate=0.000123)
    socket = tmp_path / "evaluation.sock"
    cfg, _ = configure(path, "--evaluation-backend", "shared", "--shared-eval-socket", str(socket))
    assert cfg.sandbox_timeout_s == timeout
    assert cfg.groups_per_step == 7
    assert cfg.learning_rate == 0.000123
    assert cfg.eval_cpus == 2
    assert cfg.reward_workers == 1
    assert cfg.local_eval_workers is None
    assert cfg.shared_eval_socket == str(socket)
    assert cfg.evaluation_backend == "shared"
    assert cfg.evaluation == {"local": False, "nibi": [], "vulcan": []}
    assert not hasattr(cfg, "evaluation_remotes")


def test_fresh_launch_reads_yaml_edits(configure, tmp_path):
    path = write_config(tmp_path, sandbox_timeout_s=1701)
    arguments = ("--evaluation-backend", "shared", "--shared-eval-socket", str(tmp_path / "eval.sock"))
    first, _ = configure(path, *arguments)
    write_config(tmp_path, sandbox_timeout_s=1802, groups_per_step=13)
    second, _ = configure(path, *arguments)
    assert (first.sandbox_timeout_s, second.sandbox_timeout_s) == (1701, 1802)
    assert second.groups_per_step == 13


def test_supervisor_restart_keeps_its_launch_snapshot(configure, monkeypatch, tmp_path):
    path = write_config(tmp_path, sandbox_timeout_s=1701)
    snapshot = tmp_path / "launch-snapshot.yaml"
    monkeypatch.setenv("TTT_SUPERVISOR_CONFIG_SNAPSHOT", str(snapshot))
    arguments = ("--evaluation-backend", "shared", "--shared-eval-socket", str(tmp_path / "eval.sock"))
    first, _ = configure(path, *arguments)
    write_config(tmp_path, sandbox_timeout_s=1802)
    second, _ = configure(path, *arguments)
    assert first.sandbox_timeout_s == second.sandbox_timeout_s == 1701


@pytest.mark.parametrize("include_resources", [True, False])
def test_shared_checkpoint_can_resume_standalone(configure, tmp_path, include_resources):
    path = write_config(tmp_path, sandbox_timeout_s=1701)
    _, saved = configure(path, "--evaluation-backend", "shared", "--shared-eval-socket",
                         str(tmp_path / "old-service.sock"))
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps(saved))
    values = yaml.safe_load(path.read_text())
    values.update(sandbox_timeout_s=1802, local_eval_workers=17, eval_cpus=3)
    if not include_resources:
        values.pop("evaluation")
    path.write_text(yaml.safe_dump(values))
    cfg, merged = configure(path, "--resume", str(run))
    assert cfg.evaluation_backend == "local"
    assert cfg.evaluation == {"local": True, "nibi": [], "vulcan": []}
    assert not hasattr(cfg, "shared_eval_socket")
    assert "shared_eval_socket" not in merged
    assert cfg.local_eval_workers == 17
    assert cfg.eval_cpus == 3
    assert cfg.sandbox_timeout_s == 1802


def test_manual_shared_resume_refreshes_timeout_but_preserves_training_settings(configure, tmp_path):
    path = write_config(tmp_path, sandbox_timeout_s=1701, learning_rate=0.000123)
    arguments = ("--evaluation-backend", "shared", "--shared-eval-socket", str(tmp_path / "eval.sock"))
    _, saved = configure(path, *arguments)
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps(saved))
    write_config(tmp_path, sandbox_timeout_s=1802, learning_rate=0.000456, groups_per_step=13)
    cfg, _ = configure(path, "--resume", str(run), *arguments)
    assert cfg.sandbox_timeout_s == 1802
    assert cfg.groups_per_step == 13
    assert cfg.learning_rate == 0.000123


@pytest.mark.parametrize("arguments,match", [
    (["--evaluation-backend", "shared"], "requires --shared-eval-socket"),
    (["--shared-eval-socket", "evaluation.sock"], "requires --evaluation-backend shared"),
    (["--evaluation-backend", "local", "--shared-eval-socket", "evaluation.sock"],
     "requires --evaluation-backend shared"),
    (["--evaluation-backend", "shared", "--shared-eval-socket", "evaluation.sock", "--problem-type", "ac1"],
     "problem_type to match"),
])
def test_shared_requires_explicit_valid_connection(configure, tmp_path, arguments, match):
    with pytest.raises(ValueError, match=match):
        configure(write_config(tmp_path), *arguments)


def test_shared_rejects_unsupported_problem(configure, tmp_path):
    with pytest.raises(ValueError, match="Shared evaluation supports"):
        configure(write_config(tmp_path, "erdos"), "--evaluation-backend", "shared",
                  "--shared-eval-socket", str(tmp_path / "eval.sock"))


def test_shared_rejects_special_pending_step_mode():
    args = configuration._build_arg_parser().parse_args([
        "--evaluation-backend", "shared", "--shared-eval-socket", "evaluation.sock",
        "--resume", "saved-run", "--finish-pending-step",
    ])
    with pytest.raises(ValueError, match="use ordinary --resume"):
        configure_evaluation({"problem": "ac1", "problem_type": "ac1"}, {}, {}, args, "saved-run")
