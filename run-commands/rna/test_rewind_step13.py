"""Local CPU checks for the one-time rewind. No server or model weights are used."""

from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("rna_rewind", Path(__file__).with_name("rewind-step13.py"))
rewind = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rewind)

from experiment_io import save_best_state_snapshot, save_parent_selections, save_rollout_artifacts
from search.sampler import State, make_sampler


def digest_tree(path):
    return {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in path.rglob("*") if p.is_file()}


@pytest.fixture
def history(tmp_path, monkeypatch):
    source = tmp_path / "original"
    source.mkdir()
    (source / ".resume.lock").touch()
    cfg = yaml.safe_load((ROOT / "configs/denoising.yaml").read_text())
    cfg.update(advantage_mode="hinge", evaluation_backend="local", reset=False, num_seed_states=12,
               max_buffer_size=1000, groups_per_step=10, group_size=4)
    rewind.write_json(source / "config.json", cfg)
    sampler = make_sampler(problem_name="denoising", parent_selection="puct", num_seeds=12,
                           seed_timestep=-1, puct_c=cfg["puct_c"], max_buffer_size=1000,
                           topk_children=cfg["topk_children_per_parent"], seed_states=[
                               SimpleNamespace(code="seed", value=.24, raw_score=.8, poisson=.03)
                               for _ in range(12)])
    code_by_token = {}
    states = []
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    for step in range(15):
        groups = 10 if step < 13 else 9
        parents = sampler.sample_states(groups, step_idx=step)
        picks = deepcopy(sampler.last_picks_info)
        save_parent_selections(source, step, "PUCTSampler", parents, picks)
        frontier_before = sampler.best_raw_state(maximize=False).value
        jobs = []
        for g, parent in enumerate(parents):
            for r in range(4):
                valid = r != 3
                raw = .5 - .01 * step + .0005 * g - .002 * r
                # Duplicates finish in the opposite order from their group indices.
                key = f"shared_{step}" if r == 2 else f"step{step}_group{g}_rollout{r}"
                if r == 2:
                    raw = .6 - .01 * step
                code = f"```python\ndef magic_denoise(X, **kw):\n    # {key}\n    return X\n```"
                child = State(id=f"child-{step}-{g}-{r}", timestep=step,
                              value=1 / raw if valid else 0., code=code,
                              raw_score=raw if valid else None, construction=[],
                              observation=f"output {step}-{g}-{r}", poisson=.03 if valid else None)
                jobs.append((g, r, child, parent, valid))
        for order, (g, r, child, parent, valid) in enumerate(reversed(jobs)):
            sampler.record_expansion(parent)
            if valid:
                sampler.update([(child, parent)], prune=False)
            token = 1000 + step * 100 + g * 4 + r
            code_by_token[token] = child.code
            meta = dict(step=step, group=g, parent_group=g, rollout=r,
                        node_id=child.id, parent_id=parent.id, parent_raw_score=parent.raw_score,
                        parent_timestep=parent.timestep, evaluation_order=order,
                        reward=child.value, raw_score=child.raw_score, poisson=child.poisson,
                        valid=valid, parsed=True, ran=True, archive_eligible=valid,
                        sandbox_stdout=child.observation, n_response_tokens=2)
            save_rollout_artifacts(source, step, g, r, child.code,
                                   response_token_ids=[token, 99], pending_meta=meta)
        sampler.flush()
        best = sampler.best_raw_state(maximize=False)
        save_best_state_snapshot(source, step, best, metric_name="MSE", maximize=False)
        rewind.write_json(source / f"step{step:02d}/step{step:02d}.summary.json", dict(
            step=step, completed=True, next_step=step + 1, groups_per_step=groups, group_size=4,
            planned_rollouts=groups * 4, archive_size=sampler.archive_size(),
            adapter_dir=f"adapter_step{step:03d}", hinge_frontier_before=frontier_before,
            hinge_frontier_after=best.value, result_metric_name="MSE", result_maximize=False,
            step_best_raw_score=best.raw_score, step_best_reward=best.value,
            best_seen_raw_score=best.raw_score, best_seen_reward=best.value, best_seen_step=best.timestep))
        states.append(sampler.state_dict())
        model(torch.ones(1, 1)).sum().backward()
        optimizer.step()
        optimizer.zero_grad()
    adapter = source / "adapter_step014"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"latest learner weights")
    (adapter / "adapter_config.json").write_text("{}")
    # An uncommitted adapter must never be chosen by its larger step number.
    orphan = source / "adapter_step015"
    orphan.mkdir()
    (orphan / "adapter_model.safetensors").write_bytes(b"uncommitted learner")
    payload = dict(version=2, next_step=15, adapter_dir=adapter.name, sampler=states[-1],
                   optimizer=optimizer.state_dict(), hinge_frontier=best.value)
    torch.save(payload, source / "training_state.pt")

    class Tokenizer:
        def encode(self, text, **kwargs):
            assert text == "<|return|>"
            return [99]

        def decode(self, ids):
            assert len(ids) == 1
            return code_by_token[ids[0]]

    reader = rewind.code_reader
    monkeypatch.setattr(rewind, "code_reader", lambda path: reader(path, tokenizer=Tokenizer()))
    return source, tmp_path / "rewound", cfg, states, payload


def assert_same_tensors(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_same_tensors(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_same_tensors(a, b)
    else:
        assert left == right


def test_rewind_preserves_latest_learner_and_exact_historical_search(history, monkeypatch):
    source, destination, cfg, states, original = history
    before = digest_tree(source)
    rewind.prepare(source, destination)
    restored = rewind.load_checkpoint(destination)
    assert restored["next_step"] == 13
    assert restored["sampler"] == states[12]
    assert restored["sampler"]["T"] == 13 * 40
    assert restored["hinge_frontier"] == states[12]["best_raw_min"]["value"]
    assert_same_tensors(restored["optimizer"], original["optimizer"])
    assert (destination / restored["adapter_dir"] / "adapter_model.safetensors").read_bytes() == b"latest learner weights"
    assert not (destination / "step13").exists()
    assert len((destination / "result.txt").read_text().splitlines()) == 13
    assert digest_tree(source) == before
    receipt = rewind.read_json(destination / "rewind.json")
    assert receipt["model_completed_step"] == 14
    assert len(receipt["parents"]) == 10
    original_picks = rewind.read_json(source / "step13/step13.parents.json")["parents"]
    assert [p["parent_id"] for p in receipt["parents"][:9]] == [p["parent_id"] for p in original_picks]
    assert os.stat(source / "step12/step12.best.json").st_ino != os.stat(destination / "step12/step12.best.json").st_ino

    from runtime import configuration, gpu_runtime
    import orchestrator
    assert orchestrator._load_training_checkpoint(destination)["next_step"] == 13
    monkeypatch.setenv("AVAILABLE_GPUS", "0,1,2,3")
    monkeypatch.setenv("TTT_LOCAL_EVAL_CPU_IDS", ",".join(map(str, range(200))))
    monkeypatch.delenv("TTT_SUPERVISOR_CONFIG_SNAPSHOT", raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(200)), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda *args: None, raising=False)
    monkeypatch.setattr(configuration, "generation_cpu_ids", lambda *args, **kwargs: [])
    monkeypatch.setattr(gpu_runtime, "query_gpu_memory", lambda: {})
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--config", str(destination / "rewind-launch.yaml"),
                                    "--resume", str(destination), "--hardware-profile", "B300_full_ram",
                                    "--fused-long-attention"])
    resolved, _ = configuration.load_config()
    for key, value in rewind.SETTINGS.items():
        assert getattr(resolved, key) == value
    assert (resolved.max_buffer_size, resolved.num_seed_states, resolved.reset) == (1000, 12, False)
    loaded = rewind.make_sampler(vars(resolved))
    loaded.load_state_dict(restored["sampler"])
    assert [p.id for p in loaded.sample_states(10, step_idx=13)] == [p["parent_id"] for p in receipt["parents"]]


@pytest.mark.parametrize("fault", ["missing_tokens", "completion_order", "parent_statistics"])
def test_bad_history_cannot_publish_a_run(history, fault):
    source, destination, *_ = history
    if fault == "missing_tokens":
        (source / "step01/step01_group00_rollout000.tokens.zlib").unlink()
    elif fault == "completion_order":
        path = source / "step01/step01_group00_rollout000.meta.json"
        meta = rewind.read_json(path)
        meta["evaluation_order"] = -1
        rewind.write_json(path, meta)
    else:
        path = source / "step13/step13.parents.json"
        meta = rewind.read_json(path)
        meta["parents"][0]["visit_count"] += 1
        rewind.write_json(path, meta)
    before = digest_tree(source)
    with pytest.raises((ValueError, FileNotFoundError)):
        rewind.prepare(source, destination)
    assert not destination.exists()
    assert digest_tree(source) == before


def test_relaunch_continues_branch_and_never_rewinds_again(history):
    source, destination, *_ = history
    rewind.prepare(source, destination)
    payload = rewind.load_checkpoint(destination)
    # Simulate another completed step. Drop the mmap before replacing its file.
    payload = deepcopy(payload)
    payload["next_step"] = 14
    torch.save(payload, destination / "training_state.pt")
    before = digest_tree(destination)
    rewind.prepare(source, destination)
    assert digest_tree(destination) == before
    assert rewind.load_checkpoint(destination)["next_step"] == 14


def test_active_source_and_unrelated_destination_are_preserved(history):
    source, destination, *_ = history
    with rewind.exclusive_lock(source / ".resume.lock", "rb"):
        with pytest.raises(RuntimeError, match="A process is using"):
            rewind.prepare(source, destination)
    destination.mkdir()
    (destination / "unrelated").write_text("keep")
    with pytest.raises(FileNotFoundError):
        rewind.prepare(source, destination)
    assert (destination / "unrelated").read_text() == "keep"
