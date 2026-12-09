"""Short-context completion, training masks, and the unchanged long-context mode."""

import ast
import asyncio
from array import array
from dataclasses import dataclass
import json
import os
import queue
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace
from typing import cast

import pytest
import torch
import yaml

from config_validation import validate_problem_config
from generation.short_context import (
    CONTEXT_WINDOW, PHASE1_CONTEXT, FINAL_CHANNEL, PHASE2_PREFILL,
    complete_short_context, validate_injected_span,
)
from models.coder_profiles import _apply_coder_model_profile, _resolve_coder_token_limits


ROOT = Path(__file__).resolve().parents[1]


class Tokenizer:
    specials = {"<|return|>": 1, "<|end|>": 2, "<|start|>": 3,
                "<|channel|>": 4, "<|message|>": 5}
    eos_token_id = 1
    pad_token_id = 0

    def encode(self, text, **kwargs):
        return [self.specials[part] if part in self.specials else ord(part) + 100
                for part in re.findall(r"<\|[^|]+\|>|.", text, re.DOTALL)]

    def decode(self, tokens, **kwargs):
        inverse = {value: key for key, value in self.specials.items()}
        return "".join(inverse[value] if value in inverse else chr(value - 100)
                       for value in tokens)


def functions(path, names, namespace=None):
    ns = {} if namespace is None else dict(namespace)
    tree = ast.parse(path.read_text())
    nodes = [node for node in ast.walk(tree)
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names]
    assert len(nodes) == len(names)
    for node in nodes:
        node.decorator_list = []
    module = ast.Module(body=[ast.ImportFrom(module="__future__",
                                           names=[ast.alias(name="annotations")], level=0), *nodes],
                        type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), ns)
    return SimpleNamespace(**ns)


def first_tokens(tokenizer, kind, budget):
    if kind == "early":
        return tokenizer.encode("answer<|return|>")
    if kind == "short_without_stop":
        return tokenizer.encode("short")
    suffix = {"stop_at_limit": "<|return|>", "ends_with_end": "<|end|>",
              "already_final": FINAL_CHANNEL, "force": ""}[kind]
    tail = tokenizer.encode(suffix)
    return [200] * (budget - len(tail)) + tail


@pytest.mark.parametrize("kind", ["early", "short_without_stop", "stop_at_limit",
                                  "ends_with_end", "already_final", "force"])
def test_two_phase_boundaries_and_injected_tokens(kind):
    tokenizer = Tokenizer()
    prompt = [200] * 1234
    calls = []

    async def sample(ids, budget):
        calls.append((list(ids), budget))
        tokens = (first_tokens(tokenizer, kind, budget) if len(calls) == 1
                  else [201] * (budget - 1) + [1])
        return tokens, [-0.5] * len(tokens)

    tokens, logprobs, span = asyncio.run(complete_short_context(tokenizer, prompt, sample))
    assert calls[0] == (prompt, 26_000 - len(prompt))
    if kind in {"early", "short_without_stop", "stop_at_limit"}:
        assert len(calls) == 1 and span is None
        return
    assert len(calls) == 2
    assert len(prompt) + len(tokens) == 32_768 - 50
    assert len(logprobs) == len(tokens)
    assert len(calls[1][0]) + calls[1][1] == 32_768 - 50
    if kind == "already_final":
        assert span is None
    else:
        start, end = span
        assert start == 26_000 - len(prompt)
        text = tokenizer.decode(tokens[start:end])
        assert text.startswith(PHASE2_PREFILL)
        assert text.endswith("<|start|>assistant" + FINAL_CHANNEL)
        assert ("<|end|>" in text) == (kind != "ends_with_end")
        assert logprobs[start:end] == [0.0] * (end - start)
        assert calls[1][0] == prompt + tokens[:end]


@pytest.mark.parametrize("length", [26_000, 26_001, 32_768])
def test_oversized_prompt_fails_before_sampling(length):
    async def sample(*args):
        pytest.fail("must reject the prompt before making a sampling request")

    with pytest.raises(ValueError, match="Prompt length"):
        asyncio.run(complete_short_context(Tokenizer(), [200] * length, sample))


@pytest.fixture
def official_root():
    path = Path(os.environ.get("TTT_OFFICIAL_SOURCE", ROOT.parent / "discover"))
    if not (path / "ttt_discover/tinker_utils/completers.py").is_file():
        pytest.skip("Set TTT_OFFICIAL_SOURCE to check parity against the official implementation")
    return path


@pytest.fixture
def official_completer(monkeypatch, official_root):
    path = official_root / "ttt_discover/tinker_utils/completers.py"
    source = ast.parse(path.read_text())
    nodes = [n for n in source.body if isinstance(n, ast.ClassDef)
             and n.name in {"TokensWithLogprobs", "TokenCompleter", "TwoPhaseTokenCompleter"}]
    module = ModuleType("short_context_official_completer")
    monkeypatch.setitem(sys.modules, module.__name__, module)

    class Input:
        def __init__(self, chunks):
            self.chunks = chunks
            self.length = sum(len(chunk.tokens) for chunk in chunks)

    module.__dict__.update(dataclass=dataclass, tinker=SimpleNamespace(
        ModelInput=Input, SamplingParams=lambda **kw: SimpleNamespace(**kw),
        types=SimpleNamespace(EncodedTextChunk=lambda **kw: SimpleNamespace(**kw))))
    tree = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), module.__dict__)
    return module


@pytest.mark.parametrize("kind", ["early", "short_without_stop", "stop_at_limit",
                                  "ends_with_end", "already_final", "force"])
def test_matches_official_requests_tokens_logprobs_and_masks(official_completer, kind):
    tokenizer = Tokenizer()
    prompt = [200] * 3456
    official_calls, local_calls = [], []

    def answer(calls, ids, budget):
        calls.append((list(ids), budget))
        tokens = (first_tokens(tokenizer, kind, budget) if len(calls) == 1
                  else [201] * (budget - 1) + [1])
        return tokens, [-0.75] * len(tokens)

    async def official_sample(*, prompt, num_samples, sampling_params):
        ids = [value for chunk in prompt.chunks for value in chunk.tokens]
        tokens, probs = answer(official_calls, ids, sampling_params.max_tokens)
        return SimpleNamespace(sequences=[SimpleNamespace(tokens=tokens, logprobs=probs)])

    async def local_sample(ids, budget):
        return answer(local_calls, ids, budget)

    official = official_completer.TwoPhaseTokenCompleter(
        SimpleNamespace(sample_async=official_sample), tokenizer, PHASE1_CONTEXT)
    result = asyncio.run(official(
        official_completer.tinker.ModelInput([SimpleNamespace(tokens=prompt)]), [1]))
    tokens, probs, span = asyncio.run(complete_short_context(tokenizer, prompt, local_sample))
    mask = [1.0] * len(tokens)
    if span:
        mask[span[0]:span[1]] = [0.0] * (span[1] - span[0])
    assert local_calls == official_calls
    assert tokens == result.tokens
    assert probs == result.logprobs
    assert mask == result.mask


@pytest.mark.parametrize("prefill_logprob", [0.0, -4.0])
@pytest.mark.parametrize("kl_coef", [0.0, 0.1])
def test_injection_has_trajectory_advantage_but_no_kl_correction(prefill_logprob, kl_coef):
    training = functions(ROOT / "training/trainers.py", ["reference_logprob_mean", "importance_sampling_loss"])
    old = torch.tensor([-1.0, prefill_logprob, prefill_logprob, -2.0])
    original_old = old.clone()
    base = torch.tensor([-1.3, -800.0, -900.0, -1.9])
    current = torch.tensor([-0.8, -3.0, -1.0, -2.3], requires_grad=True)
    span = (1, 3)
    center = training.reference_logprob_mean([(4, old, base, span)])
    expected_center = float(((old - base)[0] + (old - base)[3]) / 2)
    assert center == expected_center
    example = dict(old_policy_logprobs=old, reference_logprobs=base, advantage=1.2,
                   reference_logprob_mean=center, injected_token_span=span)
    loss, metrics = training.importance_sampling_loss(current, example, kl_coef)
    loss.backward()
    expected = -(current.detach()[[0, 3]] - old[[0, 3]]).exp() * (
        1.2 + kl_coef * (center - (old - base)[[0, 3]]))
    assert torch.isfinite(loss)
    torch.testing.assert_close(current.grad[1:3], -1.2 * current.detach()[1:3].exp())
    torch.testing.assert_close(current.grad[[0, 3]], expected)
    torch.testing.assert_close(old, original_old)
    ratios = (current.detach() - torch.tensor([-1., 0., 0., -2.])).exp()
    assert metrics["ratio_max"] == pytest.approx(float(ratios.max()))
    assert metrics["ratio"] == pytest.approx(float(ratios.mean()))


@pytest.mark.parametrize("kl_coef", [0.0, 0.1])
@pytest.mark.parametrize("advantage", [-1.2, 0.0, 1.2])
def test_prefill_loss_and_gradients_match_ttt_training_submission(official_root, kl_coef, advantage):
    class TensorData:
        def __init__(self, tensor):
            self.tensor, self.data = tensor, tensor.tolist()

        def to_torch(self):
            return self.tensor

        @classmethod
        def from_torch(cls, tensor):
            return cls(tensor)

    class Chunk:
        def __init__(self, tokens):
            self.tokens, self.length = list(tokens), len(tokens)

    class Input:
        def __init__(self, chunks):
            self.chunks, self.length = chunks, sum(chunk.length for chunk in chunks)

        def append_int(self, token):
            return Input(self.chunks + [Chunk([token])])

    tinker = SimpleNamespace(TensorData=TensorData, Datum=lambda **kw: SimpleNamespace(**kw),
                             ModelInput=Input, EncodedTextChunk=Chunk,
                             types=SimpleNamespace(EncodedTextChunk=Chunk))
    namespace = dict(tinker=tinker, TensorData=TensorData, torch=torch,
                     asyncio=asyncio, cast=cast, safezip=lambda *args: zip(*args, strict=True))
    prepare = functions(official_root / "ttt_discover/rl/data_processing.py", [
        "create_rightshifted_model_input_and_leftshifted_targets", "_is_prefix",
        "_flat_ob_token_len", "_flat_ob_to_model_input", "_flatten_chunks", "trajectory_to_data"], namespace)
    train = functions(official_root / "ttt_discover/rl/train.py", [
        "incorporate_kl_penalty", "remove_mask", "enqueue_forward_backward"], namespace)
    local = functions(ROOT / "training/trainers.py", ["reference_logprob_mean", "importance_sampling_loss"])
    action = SimpleNamespace(tokens=[20, 21, 22, 23], logprobs=[-1., 0., 0., -2.], mask=[1., 0., 0., 1.])
    trajectory = SimpleNamespace(transitions=[SimpleNamespace(ob=Input([Chunk([10, 11])]), ac=action)])
    datum, = prepare.trajectory_to_data(trajectory, advantage)
    base = torch.tensor([-1.3, -8., -9., -1.9])
    old = torch.tensor(action.logprobs)
    center = local.reference_logprob_mean([(4, old, base, (1, 3))])

    async def base_scores(_):
        return [None, -.2, *base.tolist()]

    if kl_coef:
        metrics = asyncio.run(train.incorporate_kl_penalty(
            [datum], SimpleNamespace(compute_logprobs_async=base_scores), kl_coef))
        assert center == metrics["kl_policy_base"]
    submitted = []

    async def forward(batch, loss_fn):
        assert loss_fn == "importance_sampling"
        submitted.extend(batch)

    asyncio.run(train.enqueue_forward_backward(
        SimpleNamespace(forward_backward_async=forward), [datum], "importance_sampling"))
    inputs = submitted[0].loss_fn_inputs
    assert "mask" not in inputs
    # Tinker's documented importance-sampling objective, using what TTT submits.
    current = torch.tensor([-.8, -3., -1., -2.3], requires_grad=True)
    reference_loss = -((current - inputs["logprobs"].to_torch()[1:]).exp()
                       * inputs["advantages"].to_torch()[1:]).sum()
    example = dict(old_policy_logprobs=old, reference_logprobs=base, advantage=advantage,
                   reference_logprob_mean=center, injected_token_span=(1, 3))
    loss, _ = local.importance_sampling_loss(current, example, kl_coef)
    torch.testing.assert_close(loss, reference_loss, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(loss, current)[0],
                               torch.autograd.grad(reference_loss, current)[0], rtol=0, atol=0)


@pytest.mark.parametrize("short", [False, True])
def test_flag_controls_limits_without_changing_long_defaults(short):
    cfg = {"coder_model_name": "openai/gpt-oss-120b", "context_short": short}
    _apply_coder_model_profile(cfg)
    _resolve_coder_token_limits(cfg)
    assert cfg["max_seq_length"] == cfg["max_new_tokens"] == (32_768 if short else 131_072)


def test_short_mode_sets_exact_limits_and_long_preserves_explicit_limits():
    for short, expected in [(True, (32768, 32768)), (False, (65536, 40000))]:
        cfg = dict(context_short=short, max_seq_length=65536, max_new_tokens=40000)
        _resolve_coder_token_limits(cfg)
        assert (cfg["max_seq_length"], cfg["max_new_tokens"]) == expected


def test_all_problem_presets_expose_a_boolean_context_flag():
    paths = list((ROOT / "configs").glob("*.yaml"))
    assert len(paths) >= 10
    for path in paths:
        cfg = yaml.safe_load(path.read_text())
        assert isinstance(cfg["context_short"], bool)
        validate_problem_config(cfg, source=path)
        cfg["context_short"] = "false"
        with pytest.raises(ValueError, match="context_short must be true or false"):
            validate_problem_config(cfg, source=path)


def test_saved_mask_metadata_round_trips(tmp_path):
    from experiment_io import save_rollout, save_rollout_artifacts, load_rollout_token_ids

    meta = dict(context_short=True, injected_token_start=2, injected_token_end=4)
    tokens = [100, 101, 102, 103, 104]
    save_rollout_artifacts(tmp_path, 0, 0, 0, "response", response_token_ids=tokens,
                           behavior_logprobs=[-1, -1, 0, 0, -1], pending_meta=meta)
    save_rollout(tmp_path, 0, 0, 0, "response", dict(meta, status="evaluated"), artifacts_already_saved=True)
    path = tmp_path / "step00/step00_group00_rollout000.meta.json"
    restored = json.loads(path.read_text())
    ids = load_rollout_token_ids(path.with_suffix("").with_suffix(".tokens.zlib"))
    assert ids == tokens
    assert validate_injected_span([restored["injected_token_start"], restored["injected_token_end"]], len(ids)) == (2, 4)


@pytest.mark.parametrize("span", [(-1, 2), (2, 6), (3, 2), (True, 2), "1,2"])
def test_invalid_restored_span_is_rejected(span):
    with pytest.raises(ValueError, match="injected token span"):
        validate_injected_span(span, 5)


@pytest.mark.parametrize("async_engine", [True, False])
def test_vllm_adapter_preserves_tokens_logprobs_and_mask(async_engine):
    from generation import gen_workers

    tokenizer = Tokenizer()
    calls = []

    def output(prompt, params):
        calls.append((prompt, params))
        tokens = [200] * 3 if len(calls) == 1 else [201, 1]
        candidate = SimpleNamespace(token_ids=tokens, text=tokenizer.decode(tokens),
                                    logprobs=[{t: SimpleNamespace(logprob=-.5)} for t in tokens])
        return SimpleNamespace(outputs=[candidate])

    async def generate(prompt, params, adapter, request):
        return output(prompt, params)

    llm = SimpleNamespace(get_tokenizer=lambda: tokenizer, generate=lambda prompts, **kw:
                          [output(prompts[0], kw["sampling_params"][0])])
    worker = functions(ROOT / "generation/gen_workers.py", ["_short_rollout"], dict(
        llm=llm, async_engine=async_engine, rank=0, seed=42, array=array,
        SamplingParams=lambda **kw: SimpleNamespace(**kw),
        RequestOutputKind=SimpleNamespace(FINAL_ONLY="final"),
        _vllm_rollout_seed=gen_workers._vllm_rollout_seed,
        _chosen_token_logprobs=gen_workers._chosen_token_logprobs,
        _canonical_generated_text=gen_workers._canonical_generated_text,
        _lora_request=lambda path: path, _next_request_id=lambda kind: kind,
        _async_final_output=generate))
    result = asyncio.run(worker._short_rollout(
        "d" * 25997, dict(temperature=1, top_p=1, return_logprobs=True,
                          full_policy_sampling=True), "adapter", 0, 0))
    text, tokens, logprobs, span = result
    start, end = span
    assert start == 3
    assert tokens[end:] == [201, 1]
    assert list(logprobs[start:end]) == [0.0] * (end - start)
    assert list(logprobs[:start]) == [-.5] * start
    assert PHASE2_PREFILL in text
    assert calls[0][1].max_tokens == 3
    assert calls[0][1].seed != calls[1][1].seed
    assert calls[1][0]["prompt_token_ids"] == tokenizer.encode("d" * 25997) + tokens[:end]
    assert calls[1][1].max_tokens + len(calls[1][0]["prompt_token_ids"]) == 32718


def test_continuous_worker_false_keeps_single_request_and_true_routes_short():
    from generation import gen_workers

    tokenizer = Tokenizer()
    calls = []
    results = queue.Queue()

    async def original(prompt, params, adapter, request):
        calls.append((prompt, params))
        return SimpleNamespace(outputs=[SimpleNamespace(token_ids=[200, 1], text="d")])

    async def short(*args):
        return "short", [200, 201, 202], None, (1, 2)

    worker = functions(ROOT / "generation/gen_workers.py", ["_generate_single_request"], dict(
        llm=SimpleNamespace(get_tokenizer=lambda: tokenizer), rank=0, seed=None,
        max_seq_length=131072, result_queue=results, array=array,
        SamplingParams=lambda **kw: SimpleNamespace(**kw),
        RequestOutputKind=SimpleNamespace(FINAL_ONLY="final"),
        _vllm_rollout_seed=gen_workers._vllm_rollout_seed,
        _canonical_generated_text=gen_workers._canonical_generated_text,
        _lora_request=lambda path: path, _next_request_id=lambda kind: kind,
        _async_final_output=original, _short_rollout=short))
    options = dict(max_new_tokens=131072, temperature=1, top_p=1, context_short=False)
    asyncio.run(worker._generate_single_request((0, None, [(0, "prompt", 1)], options)))
    assert len(calls) == 1 and calls[0][1].max_tokens == 131072 - 6
    assert len(results.get()[2][0]) == 2
    options["context_short"] = True
    asyncio.run(worker._generate_single_request((0, None, [(0, "prompt", 1)], options)))
    assert len(calls) == 1
    assert results.get()[2][0][3] == (1, 2)


def test_hf_worker_and_local_fallback_use_the_two_phase_protocol():
    from generation.gen_workers import _iter_hf_job_batches

    calls = []
    tokenizer = Tokenizer()

    def generate(**kw):
        calls.append(kw)
        tokens = [200] * 3 if len(calls) % 2 == 1 else [201, 1]
        return torch.cat((kw["input_ids"], torch.tensor([tokens])), dim=1)

    model = SimpleNamespace(generate=generate, device="cpu")
    options = dict(context_short=True, temperature=1, top_p=1)
    result = list(_iter_hf_job_batches(model, tokenizer, [(0, "d" * 25997, 2)],
                                     "cpu", 32768, options))
    assert len(calls) == 4
    assert all(row[1][0][3][0] == 3 for row in result)
    assert calls[0]["max_new_tokens"] == 3
    local = functions(ROOT / "orchestrator.py", ["generate_responses"])

    class LocalTokenizer(Tokenizer):
        def __call__(self, text, **kw):
            return SimpleNamespace(to=lambda device: SimpleNamespace(input_ids=torch.tensor([self.encode(text)])))

    generated, length = local.generate_responses(model, LocalTokenizer(), "d" * 25997, 1,
                                                 SimpleNamespace(**options))
    assert length == 25997
    assert generated[0][3][0] == 3


@pytest.mark.parametrize("problem", ["ac2", "erdos"])
def test_short_mode_uses_whole_response_and_accepts_unclosed_python(problem):
    from generation.output_validation import ttt_ac1_response_code, coder_output_issue

    extraction = functions(ROOT / "orchestrator.py", ["_rollout_code_input"], dict(
        ttt_ac1_response_code=ttt_ac1_response_code, coder_output_issue=coder_output_issue))
    tokenizer = Tokenizer()
    text = "<|channel|>analysis<|message|>\n```python\nprint(42)"
    tokens = tokenizer.encode(text)
    cfg = SimpleNamespace(problem=problem, context_short=True)
    block, issue = extraction._rollout_code_input(cfg, tokenizer, tokens, text, "")
    assert block == "```python\nprint(42)\n```" and issue is None
    cfg.context_short = False
    _, issue = extraction._rollout_code_input(cfg, tokenizer, tokens, text, "")
    assert issue is not None


@pytest.mark.parametrize("short", [False, True])
def test_hybrid_hf_forwards_flag_and_preserves_mask(short):
    from generation.gen_workers import HybridHFGenerationPool

    observed = {}
    result = ("response", [200, 201, 202], None, (1, 2)) if short else ("response", [200])

    def remote(*args, **kwargs):
        observed["remote"] = kwargs["context_short"]
        assert kwargs["counts_by_group"] == [1]
        yield 0, [result]

    def local(**kwargs):
        observed["local"] = kwargs["context_short"]
        assert kwargs["counts_by_group"] == [1]
        yield 0, [result]

    pool = HybridHFGenerationPool(
        SimpleNamespace(backend="hf", num_workers=1, iter_group_jobs=remote), local)
    generated = pool.generate_groups(["prompt"], 2, None, 32768, 1, 1, context_short=short)
    assert observed == {"local": short, "remote": short}
    assert generated[0] == [result if short else (*result, None)] * 2


@pytest.mark.parametrize("short", [False, True])
@pytest.mark.parametrize("provided_block", [False, True])
@pytest.mark.parametrize("program", [
    "def construct_function():\n    return [1.]",
    '"""A docstring with ```python embedded in it."""\ndef construct_function():\n    return [1.]',
])
def test_ac2_evaluator_preserves_ttt_extraction_and_storage(
        monkeypatch, official_root, short, provided_block, program):
    from problems import base
    from problems.ac_inequalities import ACInequalities
    from evaluation.reward import extract_python_code
    from generation.output_validation import ttt_ac1_python_block

    problem = ACInequalities(dict(problem_type="ac2", context_short=short))
    response = "```python\n" + program + "\n```"
    block = ttt_ac1_python_block(response)
    captured = []
    monkeypatch.setattr(problem, "preprocess", lambda code, parent: code)

    def sandbox(code, **kwargs):
        captured.append(code)
        return dict(ok=True, value=[1.], stdout="")

    monkeypatch.setattr(base, "run_code", sandbox)
    result = problem.compute_reward(response, base.ParentContext(), 1,
                                    final_answer_text=block if provided_block else None)
    official = functions(official_root / "ttt_discover/environments/sandbox_reward_evaluator.py",
                         ["_extract_code"], dict(re=re))
    expected = (official._extract_code(None, block) if short
                else extract_python_code(response, final_answer_text=block if provided_block else None))
    assert captured == [expected]
    assert result.code == (block if short else expected)
    assert result.valid


@pytest.mark.parametrize("short", [False, True])
@pytest.mark.parametrize("ok", [False, True])
@pytest.mark.parametrize("remote", [False, True])
def test_parent_feedback_and_saved_diagnostics(monkeypatch, short, ok, remote):
    from problems import base
    from problems.ac_inequalities import ACInequalities
    from evaluation.execution import execute_without_scoring, score_remote_execution
    from prompts.utils import render_state_context

    stdout, stderr = "  progress on stdout\n", "warning on stderr"
    traceback = "exception traceback" if not ok else ""
    monkeypatch.setattr(base, "run_code", lambda *args, **kw: dict(
        ok=ok, value=[1.], error="candidate error", stdout=stdout, stderr=stderr, traceback=traceback))
    problem = ACInequalities(dict(problem_type="ac2", context_short=short))
    block = "```python\ndef construct_function():\n    return [1.]\n```"
    if remote:
        execution, output = execute_without_scoring(
            problem, block, base.ParentContext(), 1, final_answer_text=block)
        result = score_remote_execution(problem, execution, output)
    else:
        result = problem.compute_reward(block, base.ParentContext(), 1, final_answer_text=block)
    expected = stdout if short else "\n".join(value.strip() for value in (stdout, traceback, stderr) if value)
    assert result.stdout == expected
    assert result.valid is ok
    assert result.metrics == ({"sandbox_stderr": stderr, **({"sandbox_traceback": traceback} if traceback else {})}
                              if short else {})
    parent = base.ParentContext(code=result.code, raw_score=result.raw_score, observation=result.stdout)
    prompt = render_state_context("lower bound", .97, parent)
    assert (stderr in prompt) is (not short)
    saved = functions(ROOT / "orchestrator.py", ["_saved_evaluator_output", "_evaluated_rollout_meta"], dict(json=json))
    metadata = saved._evaluated_rollout_meta({}, result)
    assert metadata["sandbox_stdout"] == expected.strip()
    if short:
        assert metadata["sandbox_stderr"] == stderr


@pytest.mark.parametrize("short", [False, True])
@pytest.mark.parametrize("backend", ["nibi", "vulcan"])
def test_remote_worker_receives_short_context_and_keeps_diagnostics(monkeypatch, tmp_path, short, backend):
    from dataclasses import asdict
    from importlib import import_module
    from evaluation.nibi import CONFIG_KEYS
    from evaluation.nibi_worker import digest
    from evaluation.execution import score_remote_execution, decode_output
    from problems import base
    from problems.registry import get_problem

    cfg = dict(problem="ac2", problem_type="ac2", context_short=short, eval_cpus=1, sandbox_timeout_s=1)
    remote_cfg = {key: cfg[key] for key in CONFIG_KEYS if key in cfg}
    remote_cfg["eval_memory_mb"] = 1024
    block = "```python\ndef construct_function():\n    return [1.]\n```"
    payload = dict(config=remote_cfg, response=block, final_answer=block, parent=asdict(base.ParentContext()))
    request = dict(id="step0-group0-rollout0", allocation="123", payload=payload, digest=digest(payload))
    (tmp_path / "request.json").write_text(json.dumps(request))
    monkeypatch.setattr(base, "run_code", lambda *args, **kw: dict(
        ok=True, value=[1.], stdout="progress", stderr="warning"))
    for name in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.setenv(name, os.environ.get(name, ""))
    import_module(f"evaluation.{backend}_worker").evaluate(tmp_path)
    outcome = json.loads((tmp_path / "outcome.json").read_text())
    result = score_remote_execution(get_problem("ac2", cfg), base.RewardResult(**outcome["result"]),
                                    decode_output(outcome["output"]))
    assert result.valid
    assert result.stdout == ("progress" if short else "progress\nwarning")
    assert result.code.startswith("```python\n") is short
    assert result.metrics == ({"sandbox_stderr": "warning"} if short else {})


@pytest.mark.parametrize("short", [False, True])
def test_real_ac2_sandbox_feedback(short):
    from problems.ac_inequalities import ACInequalities
    from problems.base import ParentContext

    block = """```python
import sys
def construct_function():
    print("candidate progress")
    print("candidate warning", file=sys.stderr)
    return [1.0]
```"""
    result = ACInequalities(dict(problem_type="ac2", context_short=short)).compute_reward(
        block, ParentContext(), 10, final_answer_text=block)
    assert result.valid, result.msg
    assert "candidate progress" in result.stdout
    # The default sandbox historically omits stderr on successful exits.
    assert "candidate warning" not in result.stdout
    if short:
        assert "candidate warning" in result.metrics["sandbox_stderr"]


@pytest.mark.parametrize("saved_short,launch_short,mismatch", [
    (None, False, False), (None, True, True), (True, True, False), (True, False, True),
])
def test_saved_remote_results_treat_missing_context_flag_as_false(
        tmp_path, saved_short, launch_short, mismatch):
    from dataclasses import asdict
    from evaluation.resume import SavedStepPool
    from evaluation.nibi_worker import digest, InfrastructureError
    from problems.base import ParentContext, RewardResult

    cfg = SimpleNamespace(problem="ac2", evaluation_backend="nibi", context_short=launch_short)
    saved = {"problem": "ac2"}
    if saved_short is not None:
        saved["context_short"] = saved_short
    directory = tmp_path / "nibi_eval"
    (directory / "requests").mkdir(parents=True)
    (directory / "results").mkdir()
    contract = dict(config=saved, deployment="source")
    (directory / "identity.json").write_text(json.dumps(dict(contract=contract)))
    identity = "step0-group0-rollout0"
    parent = ParentContext()
    payload = dict(response="response", parent=asdict(parent), final_answer="block", **contract)
    request = dict(id=identity, digest=digest(payload), payload=payload)
    (directory / "requests" / f"{identity}.json").write_text(json.dumps(request))
    result = dict(id=identity, digest=request["digest"], reward=asdict(RewardResult(
        reward=1, raw_score=1, valid=True, parsed=True, ran=True, construction=[1.])))
    (directory / "results" / f"{identity}.json").write_text(json.dumps(result))
    pool = SavedStepPool(tmp_path, 0, cfg)
    pool.identities = {identity}
    if mismatch:
        with pytest.raises(InfrastructureError, match="context_short"):
            pool.submit(identity, "response", parent, "block")
    else:
        assert pool.submit(identity, "response", parent, "block").result().reward == 1


@pytest.mark.parametrize("saved_short,launch_short,finish_pending,expected", [
    (None, False, False, False),
    (None, True, False, True),
    (True, False, False, False),
    (False, True, False, True),
    (True, False, True, True),
    (False, True, True, False),
])
def test_resume_uses_launch_flag_except_when_finishing_saved_rollouts(
        monkeypatch, tmp_path, saved_short, launch_short, finish_pending, expected):
    from runtime import configuration, gpu_runtime

    cfg = yaml.safe_load((ROOT / "configs/ac2.yaml").read_text())
    cfg["context_short"] = launch_short
    cfg["advantage_mode"] = "entropic"
    path = tmp_path / "launch.yaml"
    path.write_text(yaml.safe_dump(cfg))
    saved = dict(cfg, max_seq_length=32768 if saved_short else 131072,
                 max_new_tokens=32768 if saved_short else 131072)
    if saved_short is None:
        saved.pop("context_short")
    else:
        saved["context_short"] = saved_short
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps(saved))
    monkeypatch.setenv("AVAILABLE_GPUS", "0,1,2,3")
    for key in ("TTT_SUPERVISOR_CONFIG_SNAPSHOT", "TTT_LOCAL_EVAL_CPU_IDS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(128)), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda *args: None, raising=False)
    monkeypatch.setattr(gpu_runtime, "query_gpu_memory", lambda: {})
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--config", str(path), "--resume", str(run)]
                        + (["--finish-pending-step"] if finish_pending else []))
    resolved, _ = configuration.load_config()
    assert resolved.context_short is expected
    assert resolved.max_seq_length == resolved.max_new_tokens == (32768 if expected else 131072)
