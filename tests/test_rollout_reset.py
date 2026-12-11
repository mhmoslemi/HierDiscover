"""KL reference reset timing, checkpoint retention, and sampled-token likelihoods."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

import orchestrator
from config_validation import DEFAULT_RESET_THRESHOLD, validate_problem_config
from training.rollout_policy import ReferenceResetState


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("maximize", [True, False])
def test_four_step_gain_and_promotion_timing(maximize):
    state = ReferenceResetState()
    stats = dict(valid_fraction=1., fast_trained_examples_per_gpu=[1], result_maximize=maximize)
    direction = 1 if maximize else -1
    # Exactly 1/2500 over the first four steps. Equality does not reset.
    scores = [2500, 2500, 2500, 2500, 2500 + direction] + [2500 + direction] * 8
    promotions = []
    for step, score in enumerate(scores):
        stats["best_seen_raw_score"] = score
        learner = f"adapter_step{step:03d}"
        for skipped in [dict(valid_fraction=0.), dict(fast_trained_examples_per_gpu=[0]),
                        dict(best_seen_raw_score=None)]:
            assert state.after_update(stats | skipped, learner, DEFAULT_RESET_THRESHOLD) == (state, None)
        new, gain = state.after_update(stats, learner, DEFAULT_RESET_THRESHOLD)
        if step < 4:
            assert gain is None
        if step == 4:
            assert gain == DEFAULT_RESET_THRESHOLD
        if new.adapter_dir != state.adapter_dir:
            assert new.adapter_dir == learner
            promotions.append(step)
        state = new
    assert promotions == [8, 12]


def test_checkpoint_and_pruning_keep_the_reference_and_learner(tmp_path):
    for name in ("adapter_initial", "adapter_step004", "adapter_step006", "adapter_step007"):
        (tmp_path / name).mkdir()
    learner = tmp_path / "adapter_step007"
    frozen = ReferenceResetState("adapter_step004", (2., 2., 2., 2.))
    empty = SimpleNamespace(state_dict=lambda: {})
    orchestrator._save_training_checkpoint(tmp_path, 8, learner, empty, empty, reference_reset=frozen)
    restored = orchestrator._load_training_checkpoint(tmp_path)
    assert restored["version"] == 4
    assert restored["adapter_dir"] == learner.name
    state = ReferenceResetState(**restored["reference_reset"])
    assert state == frozen
    keep = orchestrator._live_adapter_snapshots(tmp_path, learner, state)
    assert set(orchestrator._prune_adapter_snapshots(tmp_path, keep)) == {"adapter_initial", "adapter_step006"}
    stats = dict(valid_fraction=1., best_seen_raw_score=2., result_maximize=True,
                 fast_trained_examples_per_gpu=[1])
    assert state.after_update(stats, "adapter_step008", DEFAULT_RESET_THRESHOLD) == (
        ReferenceResetState("adapter_step008", (2.,)), 0.)
    (tmp_path / frozen.adapter_dir).rmdir()
    with pytest.raises(FileNotFoundError, match="KL reference adapter"):
        orchestrator._load_training_checkpoint(tmp_path)


def test_reject_legacy_frozen_rollout_checkpoint(tmp_path):
    torch.save(dict(version=3, adapter_dir="adapter_step005", next_step=6, sampler={}, optimizer={},
                    rollout_reset=dict(adapter_dir="adapter_initial", scores=())), tmp_path / "training_state.pt")
    with pytest.raises(ValueError, match="frozen rollout generation"):
        orchestrator._load_training_checkpoint(tmp_path)


def test_presets_and_reset_validation():
    for path in (ROOT / "configs").glob("*.yaml"):
        data = yaml.safe_load(path.read_text())
        assert isinstance(data["reset"], bool) and data["reset_threshold"] == DEFAULT_RESET_THRESHOLD
        validate_problem_config(dict(data, reset=True), source=path)
    for invalid in [dict(reset="false"), dict(reset_threshold=True), dict(reset_threshold=0),
                    dict(reset_threshold=float("nan")), dict(reset_threshold=float("inf"))]:
        with pytest.raises(ValueError, match="reset"):
            validate_problem_config(data | invalid)


@pytest.mark.parametrize("launch_reset,saved,expected", [
    (True, None, True),
    (True, {}, False),
    (False, {"reset": True, "reset_threshold": 5e-5}, True),
])
def test_fresh_and_resumed_settings(monkeypatch, tmp_path, launch_reset, saved, expected):
    from runtime import configuration, gpu_runtime

    cfg = yaml.safe_load((ROOT / "configs/ac2.yaml").read_text())
    path = tmp_path / "launch.yaml"
    path.write_text(yaml.safe_dump(cfg | {"reset": launch_reset}))
    argv = ["orchestrator.py", "--config", str(path)]
    if saved is not None:
        del cfg["reset"], cfg["reset_threshold"]
        (tmp_path / "config.json").write_text(json.dumps(cfg | saved))
        argv += ["--resume", str(tmp_path)]
    monkeypatch.setenv("AVAILABLE_GPUS", "0,1,2,3")
    for key in ("TTT_SUPERVISOR_CONFIG_SNAPSHOT", "TTT_LOCAL_EVAL_CPU_IDS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(128)), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda *_: None, raising=False)
    monkeypatch.setattr(gpu_runtime, "query_gpu_memory", lambda: {})
    monkeypatch.setattr(sys, "argv", argv)
    resolved, _ = configuration.load_config()
    assert resolved.reset is expected
    assert resolved.reset_threshold == (saved or {}).get("reset_threshold", DEFAULT_RESET_THRESHOLD)


@pytest.mark.parametrize("mode", ["entropic", "hinge", "hinge2"])
@pytest.mark.parametrize("reset", [False, True])
def test_generation_follows_learner_and_only_kl_reference_resets(tmp_path, reset, mode):
    from experiment_io import load_rollout_logprobs
    from problems.base import RewardResult, SeedState
    from search.sampler import make_sampler
    from training.trainers import _initialize_behavior_logprobs, importance_sampling_loss

    cfg = SimpleNamespace(**(yaml.safe_load((ROOT / "configs/circle_packing.yaml").read_text()) | dict(
        reset=reset, no_train=False, groups_per_step=1, group_size=2, num_seed_states=1,
        evaluation_backend="local", evaluation_gpu_id=None, evaluation_shares_generation=False,
        os_scheduled_cpu_evaluation=True, generation_backend="vllm", advantage_mode=mode,
        context_short=False, max_new_tokens=100, max_seq_length=1000)))
    texts = ["```python\nx = 0\n```", "```python\nx = 1\n```"]
    # Give every adapter different token scores, independent of the filename
    # the orchestrator uses to serve it.
    def logprobs(model_step):
        return [[-1., -2. - model_step], [-3. - model_step, -4.]]

    def save_adapter(path):
        path = Path(path)
        path.mkdir(exist_ok=True)
        (path / "weights").write_text(str(model.step))

    def weights(path):
        return int((Path(path) / "weights").read_text())

    def generate(**kwargs):
        learner = weights(kwargs["adapter_path"])
        assert learner == kwargs["step_idx"] - 1 and kwargs["return_logprobs"]
        yield 0, [(text, [11, 12], lp) for text, lp in zip(texts, logprobs(learner))]

    def score(pairs, *, adapter_path, require_complete, **kwargs):
        assert require_complete and pairs == [([1, 2], [11, 12])] * 2
        reference = -1 if adapter_path is None else weights(adapter_path)
        score_calls.append(reference)
        return logprobs(reference)

    pool = SimpleNamespace(iter_group_jobs=generate, score_token_logprobs=score)
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=torch.tensor([[1, 2]]) if kwargs else [1, 2])

    problem = SimpleNamespace(name="reset_fixture", maximize=True, metric_name="score", target=2.,
                              fail_score=0., build_prompt=lambda parent: [{"role":"user", "content":"Generate."}],
                              compute_reward=lambda text, *a, **kw: RewardResult(
                                  reward=float(texts.index(text)), raw_score=float(texts.index(text)),
                                  valid=True, parsed=True, ran=True, code=text))
    sampler = make_sampler(problem_name=problem.name, num_seeds=1, seed_timestep=-1,
                           seed_states=[SeedState(code="seed", value=0., raw_score=0.)])

    def train(examples, cfg, step):
        assert len(examples) == 2 and not _initialize_behavior_logprobs(examples)
        for ex, lp, ref in zip(examples, logprobs(step - 1), logprobs(expected_reference)):
            torch.testing.assert_close(ex["old_policy_logprobs"], torch.tensor(lp))
            torch.testing.assert_close(ex["reference_logprobs"], torch.tensor(ref))
            current = (torch.tensor(lp) + 0.5).requires_grad_()
            loss, metrics = importance_sampling_loss(current, ex, cfg.kl_penalty_coef)
            assert metrics["ratio"] == pytest.approx(1.64872127)
            if expected_reference == step - 1:
                assert ex["reference_logprob_mean"] == metrics["kl_estimate"] == 0.
                without_kl, _ = importance_sampling_loss(current, ex, 0.)
                assert torch.equal(torch.autograd.grad(loss - without_kl, current)[0], torch.zeros_like(current))
        model.step = step
        return {"fast_trained_examples_per_gpu": [len(examples)]}

    # Entropic training may queue examples before rollout persistence completes.
    def enqueue(batch):
        queued.extend(batch)
        return len(batch)

    def finish(cfg, step, count, *, apply_update):
        assert apply_update and count == len(queued)
        return train(queued, cfg, step)

    trainer = SimpleNamespace(
        train_policy=train, begin_entropic_overlap=lambda *_: dict(
            queued_examples=2, supplied_old=2, supplied_reference=2, scheduled_keys={(0, 0), (0, 1)}),
        queue_entropic_overlap=enqueue, seal_entropic_overlap=lambda: None, finish_entropic_overlap=finish)
    (tmp_path / "config.json").write_text(json.dumps(vars(cfg)))
    model = SimpleNamespace(device="cpu", save_pretrained=save_adapter, step=-1)
    learner = tmp_path / "adapter_initial"
    save_adapter(learner)
    state = ReferenceResetState() if reset else None
    for step in range(11):
        # Flat best scores promote M4 and M8 after their optimizer updates.
        expected_reference = -1 if not reset or step <= 4 else (4 if step <= 8 else 8)
        queued, score_calls = [], []
        args = dict(gen_pool=pool, parallel_trainer=trainer, sampling_adapter_path=learner if reset else None,
                    reference_reset=state)
        before_step = sampler.state_dict()
        stats = orchestrator.train_step(None, model, Tokenizer(), sampler, None, step, cfg, tmp_path, problem, **args)
        assert stats["fast_trained_examples_per_gpu"] == [2]
        assert bool(queued) == (mode == "entropic")
        assert score_calls == ([] if reset and step in (5, 9) else [expected_reference])
        if reset:
            assert stats["rollout_adapter"] == learner.name
            assert stats["reference_adapter"] == ("base" if step < 5 else f"adapter_step{expected_reference:03d}")
        if step == 10:
            break  # Replay this step below from its input checkpoint.
        learner = Path(orchestrator._save_adapter(model, tmp_path, step))
        if reset:
            state, _ = state.after_update(stats, learner.name, cfg.reset_threshold)
        orchestrator._prune_adapter_snapshots(tmp_path, orchestrator._live_adapter_snapshots(tmp_path, learner, state))

    rows = []
    for file, lp in zip(sorted((tmp_path / "step10").glob("*.meta.json")), logprobs(9)):
        meta = json.loads(file.read_text())
        assert meta.get("rollout_adapter") == ("adapter_step009" if reset else None)
        assert meta.get("reference_adapter") == ("adapter_step008" if reset else None)
        assert load_rollout_logprobs(file.with_suffix("").with_suffix(".behavior_logprobs.zlib")) == lp
        rows.append({"meta": meta})
    assert len(rows) == 2
    rows[0]["meta"]["reference_adapter"] = "adapter_step004"
    sampler.load_state_dict(before_step)
    with pytest.raises(RuntimeError, match="different KL reference"):
        orchestrator.train_step(None, model, Tokenizer(), sampler, None, 10, cfg, tmp_path, problem,
                                pending_artifacts=rows, **args)
    rows[0]["meta"]["rollout_adapter"] = "adapter_initial"
    sampler.load_state_dict(before_step)
    with pytest.raises(RuntimeError, match="different sampling policy"):
        orchestrator.train_step(None, model, Tokenizer(), sampler, None, 10, cfg, tmp_path, problem,
                                pending_artifacts=rows, **args)


@pytest.mark.parametrize("async_engine", [False, True])
def test_reference_adapter_reaches_vllm_on_retry_and_at_context_limit(monkeypatch, tmp_path, async_engine):
    """Run the pool and worker queue protocol with CPU stand-ins for the two vLLM APIs."""
    from queue import Queue
    from threading import Thread
    from generation import gen_workers as workers

    calls = []

    def output(prompt, params, request):
        calls.append(request)
        # Simulate an incomplete score to force the pool to resubmit the same adapter.
        if len(calls) == 1:
            return None
        value = -1. if request is None else -float(request.id + 1)
        return SimpleNamespace(
            prompt_logprobs=[{token: value} for token in prompt["prompt_token_ids"]],
            outputs=[SimpleNamespace(logprobs=[{params.logprob_token_ids[0]: value}])])

    async def stream(prompt, *, sampling_params, lora_request, request_id):
        yield output(prompt, sampling_params, lora_request) or SimpleNamespace()

    def generate(prompts, *, sampling_params, lora_request, use_tqdm):
        return [output(prompt, params, lora_request) for prompt, params in zip(prompts, sampling_params)]

    monkeypatch.setattr(workers, "_isolate_vllm_worker_process_group", lambda: False)
    monkeypatch.setattr(workers, "_prepare_flashinfer_comm_compat", lambda: None)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(
        SamplingParams=SimpleNamespace, LLM=lambda **kw: SimpleNamespace(generate=generate)))
    monkeypatch.setitem(sys.modules, "vllm.lora.request", SimpleNamespace(
        LoRARequest=lambda name, idx, path: SimpleNamespace(id=idx, path=path)))
    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils",
                        SimpleNamespace(AsyncEngineArgs=SimpleNamespace) if async_engine else None)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(
        RequestOutputKind=SimpleNamespace(FINAL_ONLY="final")))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", SimpleNamespace(
        AsyncLLM=SimpleNamespace(from_engine_args=lambda args: SimpleNamespace(generate=stream))))

    tasks, results, ready = Queue(), Queue(), Queue()
    pool = workers.GenerationPool.__new__(workers.GenerationPool)
    pool.backend, pool.num_workers, pool.max_seq_length = "vllm", 1, 4
    pool.task_queues, pool.result_queue = [tasks], results
    phased = workers.PhasedVLLMGenerationPool.__new__(workers.PhasedVLLMGenerationPool)
    phased._pool, phased._awake = pool, True
    phased._base_policy_only, phased._shared_gpt_oss = False, False
    worker = Thread(target=workers._vllm_worker_loop, args=(0, 0, "fixture", 4, False, tasks, results, ready))
    worker.start()
    try:
        status, rank, detail = ready.get(timeout=5)
        assert status == "ready" and ("async" in detail) == async_engine
        first, second = str(tmp_path / "adapter_step004"), str(tmp_path / "adapter_step008")
        for path, expected in [(first, -2.), (None, -1.), (second, -3.), (first, -2.)]:
            scores = phased.score_token_logprobs([([10, 11], [12, 13])], adapter_path=path,
                                                 show_progress=False, require_complete=True, max_retries=1)
            assert list(scores[0]) == [expected, expected]
        assert [request.path if request else None for request in calls] == [first, first, None, second, first]
    finally:
        tasks.put(None)
        worker.join(timeout=5)
        assert not worker.is_alive()
