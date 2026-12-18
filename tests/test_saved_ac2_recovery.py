"""Recovery keeps completed AC2 rewards and never evaluates candidates again."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_completed_ac2_keeps_heights_before_batch_processing(tmp_path):
    from experiment_io import save_rollout
    from orchestrator import _evaluated_rollout_meta
    from problems.base import RewardResult
    from evaluation.resume import saved_ac2_result
    from search.sampler import CONSTRUCTION_LIMITS, PUCTSampler, State

    heights = [0.25, 1.0, 0.0] * 400
    result = RewardResult(reward=.95, raw_score=.95, valid=True, parsed=True,
                          ran=True, code="saved code", construction=heights)
    meta = _evaluated_rollout_meta({"step": 24, "group": 0, "rollout": 0}, result,
                                   construction_limits=CONSTRUCTION_LIMITS["ac2"])
    save_rollout(tmp_path, 24, 0, 0, "saved code", meta)
    persisted = json.loads((tmp_path / "step24/step24_group00_rollout000.meta.json").read_text())
    restored = saved_ac2_result(persisted, "saved code")
    assert persisted["status"] == "evaluated"
    assert restored.construction == heights
    assert not restored.metrics.get("recovered_without_construction")
    sampler = PUCTSampler(num_seeds=1, problem_name="ac2")
    parent = sampler.sample_states(1)[0]
    child = State.make(24, restored.reward, restored.code, raw_score=restored.raw_score,
                       construction=restored.construction, metrics=restored.metrics)
    assert sampler.update([(child, parent)])["unique_new"] == 1


def test_manual_recovery_preserves_archive_despite_stale_config(tmp_path, monkeypatch):
    import runpy
    import torch
    from problems.ac_inequalities import ACInequalities
    from problems.base import RewardResult
    from search.sampler import PUCTSampler, State

    sampler = PUCTSampler(num_seeds=1, problem_name="ac2", topk_children=0)
    seed = sampler.sample_states(1)[0]
    siblings = [State.make(22, .90 + i / 100, "old", raw_score=.90 + i / 100,
                          construction=[float(i + 1)] * 1200) for i in range(3)]
    sampler.update([(child, seed) for child in siblings], prune=False)
    original_ids = {s.id for s in sampler._states}
    checkpoint = {"version": 2, "next_step": 24, "adapter_dir": "adapter_step023",
                  "optimizer": {"momentum": torch.tensor([1., 2.])},
                  "sampler": sampler.state_dict()}
    torch.save(checkpoint, tmp_path / "training_state.pt")
    (tmp_path / "config.json").write_text(json.dumps(dict(
        problem="ac2", puct_c=1, max_buffer_size=1, topk_children_per_parent=1)))
    base = tmp_path / "step23_group03_rollout001"
    base.with_suffix(".meta.json").write_text(json.dumps(dict(
        step=23, parent_id=siblings[0].id, parent_value=.9, parent_raw_score=.9,
        parent_construction=json.dumps(siblings[0].construction), raw_score=.96)))
    base.with_suffix(".txt").write_text("saved program")
    heights = [0.25, 1., 0.] * 400
    monkeypatch.setattr(ACInequalities, "compute_reward", lambda *args, **kwargs:
        RewardResult(reward=.95, raw_score=.95, valid=True, parsed=True, ran=True,
                     code="saved program", construction=heights))
    script = runpy.run_path(str(ROOT / "run-commands/ac2/add-candidate.py"))
    script["add_candidate"](tmp_path, base.name, 1600)
    recovered = torch.load(tmp_path / "training_state.pt", weights_only=False)
    states = recovered["sampler"]["states"]
    assert original_ids < {s["id"] for s in states}
    assert len(states) == len(original_ids) + 1
    assert any(s["construction"] == heights and s["raw_score"] == .95 for s in states)
    assert recovered["next_step"] == 24
    assert torch.equal(recovered["optimizer"]["momentum"], checkpoint["optimizer"]["momentum"])
    backup, = tmp_path.glob("training_state.before-manual-add-*.pt")
    assert len(torch.load(backup, weights_only=False)["sampler"]["states"]) == len(original_ids)


def _ac2_recovery_fixture(run):
    from experiment_io import save_rollout_token_ids, save_rollout_logprobs

    (run / "config.json").write_text(json.dumps({"problem": "ac2", "fail_score": 0.0}))
    folder = run / "step23"
    folder.mkdir()
    (folder / "step23.parents.json").write_text(json.dumps({"rollout_config": {
        "groups_per_step": 2, "group_size": 3, "context_short": True,
        "rollout_prompt_revision": "fixture-ac2"}}))
    for group in range(2):
        for rollout in range(3):
            pending = (group, rollout) == (1, 2)
            base = folder / f"step23_group{group:02d}_rollout{rollout:03d}"
            base.with_suffix(".txt").write_text("```python\ndef construct_function(): return [1]\n```")
            base.with_suffix(".prompt.txt").write_text("saved prompt")
            save_rollout_token_ids(base.with_suffix(".tokens.zlib"), [10, 11])
            save_rollout_logprobs(base.with_suffix(".behavior_logprobs.zlib"), [-.5, -.25])
            meta = {"step": 23, "group": group, "parent_group": group, "rollout": rollout,
                    "status": "evaluation_pending" if pending else "evaluated", "n_response_tokens": 2,
                    "model_name": "fixture", "advantage_mode": "hinge", "context_short": True}
            if not pending:
                meta.update(reward=.95, raw_score=.95, valid=True, parsed=True, ran=True,
                            failure_kind="", msg="Success", sandbox_stdout="original output", poisson=None,
                            evaluation_order=3 * group + rollout)
            base.with_suffix(".meta.json").write_text(json.dumps(meta))
    return folder


def test_ac2_recovery_changes_only_explicit_rollout_and_replays_without_evaluation(tmp_path):
    from runtime.recover_ac2_step import recover
    from evaluation.resume import SavedStepPool, saved_ac2_result

    folder = _ac2_recovery_fixture(tmp_path)
    before = {path: path.read_bytes() for path in folder.iterdir() if path.is_file()}
    target = folder / "step23_group01_rollout002.meta.json"
    assert not recover(tmp_path, 23, 1, 2)["applied"]
    assert all(path.read_bytes() == data for path, data in before.items())
    assert recover(tmp_path, 23, 1, 2, apply=True)["preserved_evaluations"] == 5
    assert all(path.read_bytes() == data for path, data in before.items() if path != target)
    assert (folder / "recovery" / target.name).read_bytes() == before[target]
    after = target.read_bytes()
    assert recover(tmp_path, 23, 1, 2, apply=True)["already_recovered"]
    assert target.read_bytes() == after
    cfg = SimpleNamespace(problem="ac2", groups_per_step=8, group_size=20, context_short=True,
                          evaluation_backend="local", rollout_prompt_revision="fixture-ac2",
                          coder_model_name="fixture", advantage_mode="hinge")
    with SavedStepPool(tmp_path, 23, cfg) as pool:
        assert (cfg.groups_per_step, cfg.group_size) == (2, 3)
        assert pool.pending_count == 0 and len(pool.rows) == 6
        results = [saved_ac2_result(row["meta"], "saved code") for row in pool.rows]
        assert [result.reward for result in results] == [.95] * 5 + [0.0]
        assert all(result.valid and result.construction is None
                   and result.metrics["recovered_without_construction"] for result in results[:-1])
        assert not results[-1].valid and results[-1].failure_kind == "timeout"
        assert results[-1].metrics["manual_recovery"]["kind"] == "skip_stalled_ac2_scoring"


def test_ac2_recovery_refuses_another_missing_result_without_mutation(tmp_path):
    from runtime.recover_ac2_step import recover

    folder = _ac2_recovery_fixture(tmp_path)
    other = folder / "step23_group00_rollout000.meta.json"
    meta = json.loads(other.read_text())
    meta["status"] = "evaluation_pending"
    other.write_text(json.dumps(meta))
    target = folder / "step23_group01_rollout002.meta.json"
    original = target.read_bytes()
    with pytest.raises(ValueError, match="Another rollout"):
        recover(tmp_path, 23, 1, 2, apply=True)
    assert target.read_bytes() == original
    assert not (folder / "recovery").exists()


@pytest.mark.parametrize("model,accepted", [
    ("/root/nas/Mohammad/models/gpt-oss-120b", True),
    ("/root/nas/Mohammad/models/gpt-oss-20b", False),
    ("/root/nas/Mohammad/models/different-model", False),
])
def test_recovery_allows_relocated_base_model_but_rejects_model_changes(tmp_path, model, accepted):
    from evaluation.resume import SavedStepPool
    from runtime.recover_ac2_step import recover

    folder = _ac2_recovery_fixture(tmp_path)
    recover(tmp_path, 23, 1, 2, apply=True)
    for path in folder.glob("*.meta.json"):
        meta = json.loads(path.read_text())
        meta["model_name"] = "/home/mhm/models/gpt-oss-120b"
        path.write_text(json.dumps(meta))
    cfg = SimpleNamespace(problem="ac2", groups_per_step=8, group_size=20, context_short=True,
                          evaluation_backend="local", rollout_prompt_revision="fixture-ac2",
                          coder_model_name=model, advantage_mode="hinge")
    if accepted:
        with SavedStepPool(tmp_path, 23, cfg) as pool:
            assert pool.pending_count == 0 and len(pool.rows) == 6
    else:
        with pytest.raises(RuntimeError, match="policy settings changed"):
            with SavedStepPool(tmp_path, 23, cfg):
                pytest.fail("different base model was accepted")


def test_recovered_score_without_heights_cannot_replace_usable_parents():
    from search.sampler import PUCTSampler, State

    sampler = PUCTSampler(num_seeds=1, problem_name="ac2")
    parent = sampler.sample_states(1)[0]
    parent.construction = [1.0] * 1000
    child = State.make(23, .96, "saved code", raw_score=.96,
                       metrics={"recovered_without_construction": True})
    result = sampler.update([(child, parent)])
    assert result["unique_new"] == 0
    assert sampler.best_raw_state(maximize=True).raw_score == .96
    assert sampler.sample_states(1)[0].id == parent.id
    assert sampler.sample_states(1)[0].construction == parent.construction


def test_saved_reference_logprobs_are_reused_and_only_missing_values_are_scored(tmp_path):
    from experiment_io import save_rollout_logprobs, load_rollout_logprobs
    from runtime import trimul_evaluation

    tree = ast.parse((ROOT / "orchestrator.py").read_text())
    branch = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                  and ast.unparse(node.test) == "cfg.kl_penalty_coef"
                  and any(isinstance(child, ast.Name) and child.id == "missing_reference" for child in ast.walk(node)))
    calls = []
    records = [{"reference_logprobs": [-.1, -.2], "behavior_logprobs": [-.3, -.4],
                "job_idx": 0, "token_ids": [10, 11], "group_id": 0, "rollout_index": 0},
               {"reference_logprobs": None, "behavior_logprobs": [-.5, -.6],
                "job_idx": 0, "token_ids": [12, 13], "group_id": 0, "rollout_index": 1}]

    def score(pairs, **kwargs):
        calls.append(pairs)
        return [[-.7, -.8]]

    namespace = dict(cfg=SimpleNamespace(kl_penalty_coef=.1), vllm_logprob_records=records,
                     tokenizer=lambda prompt: SimpleNamespace(input_ids=[1, 2]),
                     prompt_jobs=[{"prompt_text": "saved prompt"}],
                     gen_pool=SimpleNamespace(score_token_logprobs=score), reference_adapter_path=None,
                     local_replay=True, trimul_evaluation=trimul_evaluation, exp_dir=tmp_path, step_idx=23,
                     save_rollout_logprobs=save_rollout_logprobs)
    compiled = compile(ast.Module(body=[branch], type_ignores=[]), "<reference-recovery>", "exec")
    exec(compiled, namespace)
    assert calls == [[([1, 2], [12, 13])]]
    assert records[0]["reference_logprobs"] == [-.1, -.2]
    assert records[1]["behavior_logprobs"] == [-.5, -.6]
    assert load_rollout_logprobs(tmp_path / "step23/step23_group00_rollout001.reference_logprobs.zlib") == pytest.approx([-.7, -.8])
    exec(compiled, namespace)
    assert len(calls) == 1
