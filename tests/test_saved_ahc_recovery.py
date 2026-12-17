"""AHC recovery preserves evaluated rewards and excludes unscored drivers."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation.resume import SavedStepPool, saved_ahc_result
from experiment_io import load_rollout_logprobs, load_rollout_token_ids
from experiment_io import save_rollout_logprobs, save_rollout_token_ids


ROOT = Path(__file__).resolve().parents[1]


def saved_batch(run):
    directory = run / "step06"
    directory.mkdir()
    cfg = SimpleNamespace(problem="ahc058", evaluation_backend="local", groups_per_step=12,
                          group_size=20, context_short=True, rollout_prompt_revision="fixture",
                          coder_model_name="fixture", advantage_mode="hinge")
    (directory / "step06.parents.json").write_text(json.dumps({"rollout_config": {
        "groups_per_step": 2, "group_size": 3, "context_short": True,
        "rollout_prompt_revision": "fixture"}}))
    for group in range(2):
        for index in range(3):
            base = directory / f"step06_group{group:02d}_rollout{index:03d}"
            base.with_suffix(".txt").write_text("```cpp\nint main() {}\n```")
            base.with_suffix(".prompt.txt").write_text(f"original prompt {group}")
            save_rollout_token_ids(base.with_suffix(".tokens.zlib"), [10, 11])
            save_rollout_logprobs(base.with_suffix(".behavior_logprobs.zlib"), [-.1, -.2])
            meta = dict(step=6, group=group, parent_group=group, rollout=index,
                        n_response_tokens=2, model_name="fixture", advantage_mode="hinge", context_short=True)
            if index == 1:
                meta.update(status="evaluation_failed", failure_kind="infrastructure",
                            msg="AHC evaluation driver failed (exit 1)", exception_type="RuntimeError")
            else:
                meta.update(status="evaluated", reward=1.5 if index else .5, raw_score=4500000 if index else 1500000,
                            valid=bool(index), parsed=True, ran=True, poisson=None, sandbox_stdout="",
                            failure_kind="" if index else "constraint", msg="original result",
                            evaluation_order=group * 3 + index, ahc_case_count=150,
                            ahc_sum_score=675000000 if index else 225000000)
            base.with_suffix(".meta.json").write_text(json.dumps(meta))
    return cfg, directory


def test_replays_completed_rewards_and_preserves_infrastructure_failures(tmp_path):
    cfg, directory = saved_batch(tmp_path)
    original = {p: p.read_bytes() for p in directory.iterdir()}
    with SavedStepPool(tmp_path, 6, cfg) as pool:
        assert (cfg.groups_per_step, cfg.group_size) == (2, 3)
        assert pool.pending_count == 0 and pool.skipped_count == 2
        results = [saved_ahc_result(row["meta"], "```cpp\nint main() {}\n```")
                   for row in pool.rows if row["meta"]["status"] == "evaluated"]
        assert [result.reward for result in results] == [.5, 1.5, .5, 1.5]
        assert [result.valid for result in results] == [False, True, False, True]
        assert all(result.code == "int main() {}" for result in results)
        assert results[1].metrics["ahc_sum_score"] == 675000000
    assert all(p.read_bytes() == contents for p, contents in original.items())


def test_pending_or_missing_saved_policy_inputs_cannot_trigger_new_evaluation(tmp_path):
    cfg, directory = saved_batch(tmp_path)
    path = directory / "step06_group00_rollout001.meta.json"
    original = path.read_bytes()
    meta = json.loads(original)
    meta["status"] = "evaluation_pending"
    path.write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match="every rollout"):
        with SavedStepPool(tmp_path, 6, cfg):
            pytest.fail("pending evaluation was accepted")
    path.write_bytes(original)
    (directory / "step06_group00_rollout000.behavior_logprobs.zlib").unlink()
    with pytest.raises(RuntimeError, match="behavior logprobs"):
        with SavedStepPool(tmp_path, 6, cfg):
            pytest.fail("missing original sampler probabilities were accepted")


def test_saved_loader_skips_failures_without_renumbering_or_rescoring(tmp_path):
    from runtime import trimul_evaluation

    cfg, _ = saved_batch(tmp_path)
    tree = ast.parse((ROOT / "orchestrator.py").read_text())
    branch = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                  and ast.unparse(node.test) == "isolated_batch is not None or pending_artifacts is not None"
                  and any(isinstance(n, ast.Name) and n.id == "saved_rows" for n in ast.walk(node)))
    counts = {0: 0, 1: 0}
    restored = []

    def queue(group, text, token_ids, behavior, span, *, saved_meta):
        assert saved_meta["status"] == "evaluated"
        assert counts[group] == saved_meta["rollout"]
        restored.append((group, counts[group], saved_meta["reward"]))
        counts[group] += 1
        return {}

    with SavedStepPool(tmp_path, 6, cfg) as pool:
        namespace = dict(isolated_batch=None, pending_artifacts=pool.rows, local_replay=True,
                         cfg=cfg, rollout_policy_meta={}, step_idx=6, exp_dir=tmp_path,
                         trimul_evaluation=trimul_evaluation, queued_by_parent=counts,
                         prompt_jobs=[{}, {}], load_rollout_token_ids=load_rollout_token_ids,
                         load_rollout_logprobs=load_rollout_logprobs, _queue_rollout=queue,
                         saved_step_pool=pool, pending_evaluations=0)
        exec(compile(ast.Module(body=[branch], type_ignores=[]), "<saved-loader>", "exec"), namespace)
    assert counts == {0: 3, 1: 3}
    assert restored == [(0, 0, .5), (0, 2, 1.5), (1, 0, .5), (1, 2, 1.5)]


def test_live_driver_failure_is_not_a_zero_reward_training_example():
    from concurrent.futures import Future
    from evaluation.ahc import AHCDriverError
    from problems.ahc import AHC
    from problems.base import ParentContext, RewardResult

    problem = AHC({"problem": "ahc058"})

    def fail(*args):
        raise AHCDriverError("Ray grpc server: Address already in use")

    problem._evaluator = SimpleNamespace(evaluate=fail)
    failed = problem.compute_reward("```cpp\nint main() {}\n```", ParentContext(), 600)
    assert failed.failure_kind == "infrastructure" and failed.raw_score is None
    tree = ast.parse((ROOT / "orchestrator.py").read_text())
    functions = [node for node in tree.body if getattr(node, "name", "") in {
        "_exclude_ahc_driver_failures", "_evaluated_rollout_meta"}]
    namespace = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "<failed-driver>", "exec"), namespace)
    meta = namespace["_evaluated_rollout_meta"]({"step": 6, "rollout": 1}, failed)
    assert meta["status"] == "evaluation_failed" and "reward" not in meta
    records = {0: [{"rollout_index": i} for i in range(3)]}
    futures = {0: []}
    for result in (RewardResult(reward=1, valid=True), failed,
                   RewardResult(reward=0, valid=False, failure_kind="code")):
        future = Future()
        future.set_result(result)
        futures[0].append(future)
    assert namespace["_exclude_ahc_driver_failures"](records, futures) == 1
    assert [record["rollout_index"] for record in records[0]] == [0, 2]
    assert [future.result().reward for future in futures[0]] == [1, 0]
