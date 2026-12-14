"""Recovery must retain the completed step, trained state, and best parent."""

import importlib.util
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluation.resume import InfrastructureError, restart_from_checkpoint
from runtime import configuration, gpu_runtime
from search.sampler import State, make_sampler

spec = importlib.util.spec_from_file_location("erdos_resume_check", Path(__file__).with_name("check-resume10.py"))
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)


@pytest.fixture
def recovered(tmp_path):
    cfg = dict(problem="erdos", advantage_mode="hinge", parent_selection="puct", puct_c=1.,
               max_buffer_size=1000, topk_children_per_parent=2,
               coder_model_name="openai/gpt-oss-120b", groups_per_step=8, group_size=64,
               budget_s=1000, sandbox_timeout_s=1100)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    sampler = make_sampler(problem_name="erdos", num_seeds=1)
    states = [State.make(timestep=9, value=1. / (recovery.STEP9_BEST + i * 1e-6),
                         raw_score=recovery.STEP9_BEST + i * 1e-6, code=f"candidate_{i}",
                         construction=[float(i + 1), 1.]) for i in range(7)]
    sampler.import_legacy_states(states)
    step = tmp_path / "step09"
    step.mkdir()
    (step / "step09.best.json").write_text(json.dumps(dict(
        raw_score=recovery.STEP9_BEST, completed_step=9, state_id=states[0].id)))
    (step / "step09.summary.json").write_text(json.dumps(dict(
        completed=True, next_step=10, adapter_dir="adapter_step009")))
    adapter = tmp_path / "adapter_step009"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"fixture")
    payload = dict(version=2, next_step=10, adapter_dir=adapter.name,
                   sampler=sampler.state_dict(), optimizer={"state": {0: {"step": torch.tensor(10)}}},
                   hinge_frontier=1. / recovery.STEP9_BEST)
    torch.save(payload, tmp_path / "training_state.pt")
    return tmp_path, payload


def test_recovered_checkpoint_selects_step9_best_without_changes(recovered, capsys):
    run, payload = recovered
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    assert recovery.check_run(run) == 10
    assert "parent 0: 0.380870928105353" in capsys.readouterr().out
    with restart_from_checkpoint(run, 10, local_only=True):
        assert (run / "step09/step09.summary.json").is_file()
    assert all(path.read_bytes() == value for path, value in before.items())
    assert not (run / "_restarted_steps").exists()


@pytest.mark.parametrize("fault,message", [
    ("old_checkpoint", "checkpoint would restart step 9"),
    ("old_archive", "search archive lost"),
    ("missing_adapter", "Missing matching trained adapter"),
    ("missing_optimizer", "Missing saved optimizer state"),
])
def test_invalid_recovery_refuses_to_launch(recovered, fault, message):
    run, payload = recovered
    if fault == "old_checkpoint":
        payload["next_step"] = 9
    elif fault == "old_archive":
        payload["sampler"]["states"] = [s for s in payload["sampler"]["states"] if s["timestep"] != 9]
        payload["sampler"]["best_raw_min"] = None
        payload["sampler"]["best_raw_max"] = None
    elif fault == "missing_optimizer":
        payload["optimizer"]["state"] = {}
    else:
        (run / "adapter_step009/adapter_model.safetensors").unlink()
    torch.save(payload, run / "training_state.pt")
    with pytest.raises(ValueError, match=message):
        recovery.check_run(run)
    assert (run / "step09/step09.summary.json").is_file()


@pytest.mark.parametrize("next_step", [8, 9])
def test_completed_step_is_never_archived_as_unfinished(recovered, next_step):
    run, _ = recovered
    route = run / "evaluation_routes"
    route.mkdir()
    (route / "sentinel").write_text("keep controller artifacts too")
    with pytest.raises(InfrastructureError, match="Completed step09.*newer than checkpoint"):
        with restart_from_checkpoint(run, next_step, local_only=False):
            pytest.fail("A stale checkpoint was accepted")
    assert (run / "step09/step09.summary.json").is_file()
    assert (route / "sentinel").is_file()
    assert not (run / "_restarted_steps").exists()


def test_unfinished_next_step_still_backed_up(recovered):
    run, _ = recovered
    step = run / "step10"
    step.mkdir()
    (step / "candidate.txt").write_text("preserve unfinished work")
    with restart_from_checkpoint(run, 10, local_only=True):
        assert not step.exists()
    assert (run / "step09/step09.summary.json").is_file()
    assert len(list((run / "_restarted_steps").glob("step10_*/step10/candidate.txt"))) == 1


def test_launch_resources_and_ten_more_steps(recovered, monkeypatch):
    run, _ = recovered
    monkeypatch.setenv("AVAILABLE_GPUS", "6")
    monkeypatch.setenv("TTT_LOCAL_EVAL_CPU_IDS", ",".join(map(str, range(128))))
    for key in ("CONFIG_SNAPSHOT", "RUN_FILE", "EVAL_FILE"):
        monkeypatch.delenv("TTT_SUPERVISOR_" + key, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(128)), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda *args: None, raising=False)
    monkeypatch.setattr(configuration, "generation_cpu_ids", lambda *args, **kwargs: [])
    monkeypatch.setattr(gpu_runtime, "query_gpu_memory", lambda: {})
    monkeypatch.setattr(sys, "argv", [
        "orchestrator.py", "--config", str(Path(__file__).with_name("resume-1206-gpu6.yaml")),
        "--hardware-profile", "B300_full_ram", "--fused-long-attention", "--resume", str(run),
        "--num-steps", "20", "--evaluation-backend", "local",
    ])
    cfg, _ = configuration.load_config()
    assert cfg.num_steps == 20
    assert (cfg.groups_per_step, cfg.group_size) == (7, 80)
    assert (cfg.budget_s, cfg.sandbox_timeout_s, cfg.local_eval_workers) == (1600, 1650, 50)
    assert cfg.gpu_ids == cfg.training_gpu_ids == "6"
    assert cfg.num_gpus == cfg.num_training_gpus == 1
    assert cfg.evaluation == {"local": True, "nibi": [], "vulcan": []}
    assert not cfg.reset


def test_prepare_keeps_b300_learner_and_restores_full_b200_search(recovered):
    source, donor = recovered
    bundle = source / "bundle"
    bundle.mkdir()
    shutil.copytree(source / "step09", bundle / "step09")
    shutil.copy2(source / "config.json", bundle / "config.json")
    (bundle / "search_state.json").write_text(json.dumps(dict(
        version=1, source="B200/run", completed_step=9, next_step=10,
        sampler=donor["sampler"], hinge_frontier=donor["hinge_frontier"])))
    manifest = {str(p.relative_to(bundle)): dict(size=p.stat().st_size,
                sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                for p in bundle.rglob("*") if p.is_file()}
    (bundle / "manifest.json").write_text(json.dumps(dict(version=1, files=manifest)))
    # B300 has the old trained pair and an abandoned, newly generated step 9.
    old = dict(donor, next_step=9, adapter_dir="adapter_step008",
               sampler=make_sampler(problem_name="erdos", num_seeds=1).state_dict(),
               hinge_frontier=2.5, optimizer={"state": {0: {"step": torch.tensor(8)}}})
    torch.save(old, source / "training_state.pt")
    (source / "adapter_step009").rename(source / "adapter_step008")
    shutil.rmtree(source / "step09")
    (source / "step09").mkdir()
    (source / "step09/unfinished.txt").write_text("keep this discarded attempt untouched")
    for step in range(9):
        directory = source / f"step{step:02d}"
        directory.mkdir()
        (directory / f"step{step:02d}.summary.json").write_text(json.dumps(dict(
            completed=True, next_step=step + 1, adapter_dir=f"adapter_step{step:03d}")))
    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    destination = source.parent / f"{source.name}-resume10"
    assert recovery.prepare_run(source, bundle, destination) == 10
    assert all(p.read_bytes() == data for p, data in before.items())
    actual = torch.load(str(destination / "training_state.pt"), weights_only=False)
    assert actual["next_step"] == 10 and actual["adapter_dir"] == "adapter_initial"
    assert actual["optimizer"]["state"][0]["step"].item() == 8
    assert actual["sampler"] == donor["sampler"]
    assert actual["hinge_frontier"] == donor["hinge_frontier"]
    assert actual["search_recovery"]["learner_completed_step"] == 8
    assert (destination / "adapter_initial/adapter_model.safetensors").read_bytes() == b"fixture"
    assert (destination / "step09/step09.best.json").read_bytes() == (bundle / "step09/step09.best.json").read_bytes()
    assert not (destination / "step09/unfinished.txt").exists()
    initial = (destination / "training_state.pt").read_bytes()
    assert recovery.prepare_run(source, bundle, destination) == 10
    assert (destination / "training_state.pt").read_bytes() == initial
