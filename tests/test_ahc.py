"""AHC parity against pinned source plus transport and optional Linux execution."""

import ast
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
import yaml

from analysis.plot_erdos_best_curve import _display_target, config_caption, plot_best_curve
from config_validation import validate_problem_config
from evaluation.ahc_reporting import format_score, step_totals, total_from_mean
from experiment_io import StepPlotter, append_step_result, save_step_summary
from runtime import configuration, gpu_runtime
from evaluation.ahc import AHCEvaluator, pool_layout, record_identity
from evaluation.ahc_assets import COMPILE_COMMAND, ROOT, SOURCE, verify_cache, verify_sources
from evaluation.shared_service import receive, send
from generation.output_validation import ttt_cpp_program, ttt_response_text
from problems.base import ParentContext
from problems.registry import get_problem
from prompts.task.ahc import render_chat


def load_config(problem):
    return yaml.safe_load((ROOT / "configs" / f"{problem}.yaml").read_text())


def reference_nodes(relative, *names):
    tree = ast.parse((SOURCE / relative).read_text())
    return [node for node in tree.body if getattr(node, "name", None) in names]


def execute(nodes, namespace):
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    tree = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
    exec(compile(tree, "<pinned-upstream-reference>", "exec"), namespace)
    return namespace


def reference_state():
    cls, = reference_nodes("reference/state.py", "State")
    method = next(node for node in cls.body if getattr(node, "name", "") == "to_prompt")
    namespace = execute([method], {})

    class State:
        to_prompt = namespace["to_prompt"]

        def __init__(self, **fields):
            self.parent_values = []
            self.observation = ""
            self.__dict__.update(fields)

    return State


def reference_environment():
    from examples.ahc.prompt import AHC039_PROMPT, AHC058_PROMPT
    namespace = {"Environment": object, "AhcRewardEvaluator": object, "State": reference_state(),
                 "AHC039_PROMPT": AHC039_PROMPT, "AHC058_PROMPT": AHC058_PROMPT}
    return execute(reference_nodes("env.py", "AhcEnv"), namespace)["AhcEnv"]


@pytest.mark.parametrize("problem", ["ahc039", "ahc058"])
def test_prompt_and_seed_match_official_environment(problem):
    cfg = {**load_config(problem), "budget_s": 2,
           "target": 5000 if problem == "ahc039" else 6500000}
    actual = get_problem(problem, cfg)
    reference = reference_environment()
    initial = reference.create_initial_state(problem)
    seeds = actual.seed_states()
    assert len(seeds) == cfg["num_seed_states"]
    for seed in seeds:
        assert seed.code == initial.code
        assert seed.raw_score == initial.value
        assert seed.value == initial.value / actual.divisor
        assert seed.construction is None
    for code, raw in [(initial.code, initial.value), ("int main() { return 0; }", 4000.125), ("", None)]:
        state = reference_state()(code=code, value=raw, construction=[])
        env = reference()
        env.problem_type, env.initial_state = problem, state
        parent = ParentContext(code=code, raw_score=raw, observation="diagnostics stay out of AHC prompts")
        assert actual.build_prompt(parent) == [{"role": "user", "content": env.get_question()}]


class Tokenizer:
    def encode(self, text, **kwargs):
        if text == "<|return|>":
            return [999999]
        return list(text.encode())

    def decode(self, ids):
        return bytes(ids).decode()


def test_full_chat_wrapper_matches_upstream_renderer():
    renderer, = reference_nodes("reference/renderers.py", "Renderer")
    build = next(node for node in renderer.body if getattr(node, "name", "") == "build_generation_prompt")

    class Base:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

    namespace = {"Renderer": Base, "tinker": SimpleNamespace(
        types=SimpleNamespace(EncodedTextChunk=SimpleNamespace), ModelInput=SimpleNamespace),
        "Message": dict, "RenderedMessage": dict, "datetime": datetime}
    execute([build, *reference_nodes("reference/renderers.py", "GptOssRenderer")], namespace)
    Base.build_generation_prompt = namespace["build_generation_prompt"]
    official = namespace["GptOssRenderer"](Tokenizer(), use_system_prompt=True,
                                           reasoning_effort="high", current_date="2026-12-15")
    messages = [{"role": "user", "content": "C++ question\n"}]
    result = official.build_generation_prompt(messages)
    expected = Tokenizer().decode([token for chunk in result.chunks for token in chunk.tokens])
    assert render_chat(messages, current_date="2026-12-15") == expected


@pytest.mark.parametrize("response", [
    "```cpp\nint main() {}\n```", "```cpp\nint main() {}", "```cpp\n\n```",
    "```cpp\nold\n```\n```cpp\nnew\n```", "```python\nint main() {}\n```",
    "```C++\nint main() {}\n```", "```cpp int main() {} ```", "no code",
    "analysis ```cpp\nold\n```\n<|channel|>final<|message|>```cpp\nint main() {}\n```",
])
def test_cpp_parser_matches_upstream(response):
    namespace = execute(reference_nodes("reference/dataset_builder.py", "last_codeblock_postprocess"), {"re": re})
    expected = namespace["last_codeblock_postprocess"](response, codeblock_seps=["cpp"], keep_separators=False)
    assert ttt_cpp_program(response) == expected


def test_rollout_gate_accepts_cpp_in_both_context_modes():
    tree = ast.parse((ROOT / "orchestrator.py").read_text())
    node = next(node for node in tree.body if getattr(node, "name", "") == "_rollout_code_input")
    gate = execute([node], {})["_rollout_code_input"]
    tokenizer = Tokenizer()
    response = "analysis\n```cpp\nint main(){}\n```"
    tokens = tokenizer.encode(response) + [999999]
    for short in (False, True):
        assert gate(SimpleNamespace(problem="ahc039", context_short=short), tokenizer,
                    tokens, response, "") == (response, None)
    with pytest.raises(ValueError, match="multiple"):
        ttt_response_text(tokenizer, tokens + [999999])


@pytest.mark.parametrize("problem,accepted", [("ahc039", 150), ("ahc039", 149), ("ahc058", 150), ("ahc058", 0)])
def test_reward_and_partial_failures_match_official_evaluator(monkeypatch, problem, accepted):
    cases = [{"judge_result": "ACCEPTED" if i < accepted else "WRONG_ANSWER",
              "absolute_score": 3000 if i < accepted else 0} for i in range(150)]
    raw = {"case_results": [SimpleNamespace(**case) for case in cases]}
    calls = []

    def run(code, **kwargs):
        calls.append(kwargs)
        return raw

    monkeypatch.setitem(sys.modules, "examples.ahc.lib.result",
                        SimpleNamespace(JudgeResult=SimpleNamespace(ACCEPTED="ACCEPTED")))
    namespace = execute(reference_nodes("env.py", "AhcRewardEvaluator"),
                        {"BaseRewardEvaluator": object, "run_ale_bench_task": run, "CPUS_PER_TASK": 2})
    expected = namespace["AhcRewardEvaluator"](problem_type=problem, log_dir="unused").get_reward("int main(){}", None)
    actual = get_problem(problem, load_config(problem)).score({"case_results": cases}, "ignore diagnostics")
    assert (actual.reward, actual.raw_score, actual.valid, actual.stdout, actual.construction) == (
        expected["reward"], expected["raw_score"], bool(expected["correctness"]),
        expected["stdout"], expected["result_construction"])
    assert actual.msg.startswith(expected["msg"] + "; avg=")
    assert actual.metrics["ahc_case_count"] == 150
    assert actual.metrics["ahc_sum_score"] == accepted * 3000
    assert f"sum={accepted * 3000:,}" in actual.msg
    assert calls == [{"problem_id": problem, "lite_version": False, "log_dir": "unused", "num_cpus_per_task": 2}]
    if accepted == 149:
        assert actual.reward > 0 and not actual.valid


def test_compute_reward_preserves_score_contract_and_remote_capture(monkeypatch):
    from evaluation.execution import execute_without_scoring, score_remote_execution
    problem = get_problem("ahc039", load_config("ahc039"))
    calls = []

    def evaluate(name, code, timeout):
        calls.append((name, code, timeout))
        return {"case_results": [{"judge_result": "ACCEPTED", "absolute_score": 1}] * 150}

    problem._evaluator = SimpleNamespace(evaluate=evaluate)
    text = "```cpp\nint main(){}\n```"
    execution, output = execute_without_scoring(problem, text, ParentContext(), 8000)
    result = score_remote_execution(problem, execution, output)
    assert result.valid and result.parsed and result.ran
    assert result.raw_score == 1 and result.reward == 1 / 1500
    assert result.code == "int main(){}" and result.stdout == ""
    assert calls == [("ahc039", "int main(){}", 8000)]
    assert not problem.compute_reward("```python\npass\n```", ParentContext(), 8000).parsed


def test_presets_validate_and_ahc_settings_can_be_changed():
    for name in ("ac2", "ahc039", "ahc058"):
        cfg = load_config(name)
        validate_problem_config(cfg)
        if name == "ac2":
            continue
        assert cfg["eval_python"] == "../env_cpp/bin/python3"
        for field, value in [("budget_s", 10), ("eval_cpus", 1), ("target", 99),
                             ("reward_workers", 2), ("fail_score", -1),
                             ("coder_reasoning_effort", "low"), ("sandbox_timeout_s", 2)]:
            changed = {**cfg, field: value}
            validate_problem_config(changed)
            get_problem(name, changed)
        for watchdog in (None, "8000", True, 0):
            with pytest.raises(ValueError):
                validate_problem_config({**cfg, "sandbox_timeout_s": watchdog})
        with pytest.raises(ValueError):
            validate_problem_config({**cfg, "evaluation": {"local": True, "nibi": [123], "vulcan": []}})


def test_candidate_count_does_not_multiply_cpu_pool():
    layout = pool_layout(range(64), 140, 2, 160)
    assert layout == {"workers": 140, "cpu_ids": list(range(64))}
    assert pool_layout(range(64), 3, 2, 160) == {"workers": 3, "cpu_ids": list(range(6))}
    assert pool_layout(range(63), None, 2, 160)["workers"] == 31
    assert pool_layout([0], 140, 1, 160) == {"workers": 140, "cpu_ids": [0]}
    assert pool_layout(range(224), 280, 1, 1200) == {"workers": 280, "cpu_ids": list(range(224))}
    assert pool_layout(range(64), 3, 4, 160) == {"workers": 3, "cpu_ids": list(range(12))}
    with pytest.raises(ValueError):
        pool_layout([0], 140, 2, 160)


@pytest.mark.parametrize("allocation", ["accepted", "clipped", "denied"])
def test_startup_restores_reserved_cpus_before_preflight(monkeypatch, tmp_path, allocation):
    from evaluation import ahc_worker

    requested = {2, 3, 4, 5}
    current = {0}  # Inherited trainer mask, narrower than the launch allocation.
    events = []

    def assign(pid, cpus):
        nonlocal current
        assert pid == 0 and cpus == requested
        events.append("assign")
        if allocation == "denied":
            raise PermissionError("CPU allocation denied by OS")
        current = requested if allocation == "accepted" else {2, 3}

    def preflight(problem):
        assert current == requested
        events.append("preflight")
        raise RuntimeError("stop before Ray startup")

    monkeypatch.setattr(os, "sched_setaffinity", assign, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: current, raising=False)
    monkeypatch.setattr(ahc_worker, "require_environment", preflight)
    monkeypatch.setattr(ahc_worker.sys, "stdin", SimpleNamespace(fileno=lambda: 0))
    monkeypatch.setenv("TTT_AHC_OWNER", "startup-test")
    monkeypatch.setenv("ALE_BENCH_CACHE", str(tmp_path))
    monkeypatch.setattr(ahc_worker.threading, "Thread", lambda **kwargs: SimpleNamespace(
        start=lambda: events.append("watcher")))
    error, message = {
        "accepted": (RuntimeError, "stop before Ray startup"),
        "clipped": (RuntimeError, "requested.*allowed"),
        "denied": (PermissionError, "CPU allocation denied by OS"),
    }[allocation]
    with pytest.raises(error, match=message):
        ahc_worker.serve({"cpu_ids": sorted(requested), "eval_cpus": 2,
                          "problem": "ahc039", "cache": str(tmp_path), "directory": str(tmp_path)})
    assert events == (["assign", "watcher", "preflight"] if allocation == "accepted" else ["assign"])


def test_startup_failure_exits_cleanly_with_parent_pipe_open():
    # Exercise actual Python shutdown while the watcher is blocked on stdin.
    # No Ray, compiler, socket, or server is started by this child.
    script = """
import os
import threading
from evaluation import ahc_worker as worker
read_started = threading.Event()
read = os.read
def observed_read(fd, size):
    read_started.set()
    return read(fd, size)
def fail_preflight(problem):
    assert read_started.wait(5), 'parent watcher did not start'
    raise RuntimeError('intentional preflight failure')
os.read = observed_read
os.sched_setaffinity = lambda pid, cpus: None
os.sched_getaffinity = lambda pid: {2, 3}
os.environ['TTT_AHC_OWNER'] = 'startup-failure-test'
worker.require_environment = fail_preflight
worker.serve({'cpu_ids': [2, 3], 'eval_cpus': 2, 'problem': 'ahc039', 'cache': '.'})
"""
    process = subprocess.Popen([sys.executable, "-B", "-c", script], cwd=ROOT,
                               stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE, text=True)
    try:
        # communicate() would close stdin and hide the reported failure.
        assert process.wait(timeout=10) == 1
        error = process.stderr.read()
        assert "intentional preflight failure" in error
        assert "Fatal Python error" not in error
        assert "_enter_buffered_busy" not in error
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        process.stdin.close()
        process.stderr.close()


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_parent_eof_still_cleans_owned_processes_and_exits(tmp_path, cleanup_fails):
    marker = tmp_path / "cleanup.json"
    script = """
import json
import sys
from pathlib import Path
from evaluation import ahc_worker as worker
def cleanup(key, owner):
    Path(sys.argv[1]).write_text(json.dumps([key, owner]))
    if sys.argv[2] == 'True':
        raise RuntimeError('native child still exiting')
worker.stop_owned_processes = cleanup
worker._watch_parent(sys.stdin.fileno(), 'parent-eof-test')
"""
    result = subprocess.run([sys.executable, "-B", "-c", script, str(marker), str(cleanup_fails)], cwd=ROOT,
                            input="unexpected pipe data\n", capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert json.loads(marker.read_text()) == ["TTT_AHC_OWNER", "parent-eof-test"]


@pytest.mark.parametrize("name", ["ahc039", "ahc058"])
def test_custom_budget_target_reasoning_and_failure_reward(name):
    cfg = {**load_config(name), "budget_s": 10, "target": 123, "eval_cpus": 4,
           "fail_score": -7, "coder_reasoning_effort": "low", "sandbox_timeout_s": 30}
    validate_problem_config(cfg)
    problem = get_problem(name, cfg)
    messages = problem.build_prompt(ParentContext())
    assert "Target performance: 123" in messages[0]["content"]
    assert "entire 10 second time limit" in messages[0]["content"]
    assert "Reasoning: low" in render_chat(messages, reasoning_effort=cfg["coder_reasoning_effort"])
    assert problem.compute_reward("no code", ParentContext(), 30).reward == -7
    assert problem.score({"msg": "Invalid code: missing main function"}).reward == -7


@pytest.mark.parametrize("name", ["ahc039", "ahc058"])
@pytest.mark.parametrize("budget,cpus", [(2, 2), (10, 4), (3.5, 1)])
def test_configured_limits_reach_all_cases_without_ray_server(monkeypatch, tmp_path, name, budget, cpus):
    import time
    import ray
    # Upstream utils initializes Ray during import; intercept before loading it.
    monkeypatch.setattr(ray, "init", lambda **kwargs: None)
    monkeypatch.setattr(ray, "shutdown", lambda: None)
    from evaluation.ahc_worker import evaluate_file
    from examples.ahc.lib import eval_task
    from examples.ahc.lib.result import CaseResult, JudgeResult
    from examples.ahc.lib.tool_wrappers import case_runner

    reservations, cases = [], []

    class ImmediateTask:
        def __init__(self, function):
            self.function = function

        def options(self, **options):
            return self

        def remote(self, *args, **kwargs):
            return self.function(*args, **kwargs)

    def remote(**options):
        reservations.append(options["num_cpus"])
        return ImmediateTask

    def run_case(*args, **kwargs):
        cases.append((args[4], args[5], args[8]))  # problem, time limit, case index
        return CaseResult(judge_result=JudgeResult.ACCEPTED, message="",
                          absolute_score=100, execution_time=0.01, memory_usage=1024)

    monkeypatch.setattr(ray, "remote", remote)
    monkeypatch.setattr(ray, "get", lambda result: result)
    monkeypatch.setattr(eval_task, "_exec_fn", None)
    monkeypatch.setattr(eval_task, "load_cached_public_inputs", lambda **kwargs: ["input"] * 150)
    cache = tmp_path / "cache"
    (cache / "tester_binaries").mkdir(parents=True)
    (cache / "tester_binaries" / f"{name}_tester").touch()
    monkeypatch.setenv("ALE_BENCH_CACHE", str(cache))
    monkeypatch.setenv("TTT_AHC_JOB_TOKEN", "local-test")
    monkeypatch.setenv("TTT_AHC_OWNER", "local-test")
    monkeypatch.setattr(case_runner, "run_compile_container", lambda *args, **kwargs: None)
    monkeypatch.setattr(case_runner, "run_single_case_remote", run_case)
    monkeypatch.setattr(case_runner, "time", SimpleNamespace(perf_counter=time.perf_counter, sleep=lambda _: None))

    request = tmp_path / "request.json"
    result = tmp_path / "result.json"
    request.write_text(json.dumps({"problem": name, "code": "int main(){}",
                                   "budget_s": budget, "eval_cpus": cpus}))
    evaluate_file(request, result, "mocked-no-server")
    output = json.loads(result.read_text())
    assert len(output["case_results"]) == 150
    assert all(case["judge_result"] == "ACCEPTED" for case in output["case_results"])
    assert reservations == [cpus, cpus]  # outer task and per-case task
    assert sorted(cases) == [(name, budget, i) for i in range(150)]


def test_documented_sources_and_compile_command_verified():
    verify_sources()
    from enum import Enum
    namespace = execute(reference_nodes("lib/code_language.py", "CodeLanguage", "JudgeVersion", "get_compile_command"), {"Enum": Enum})
    assert COMPILE_COMMAND == namespace["get_compile_command"](
        namespace["CodeLanguage"].CPP20, namespace["JudgeVersion"].V202301)


@pytest.mark.parametrize("problem", ["ahc039", "ahc058"])
def test_downloaded_cache_has_exact_pinned_seeds(problem):
    from evaluation.ahc_assets import cache_directory
    if not cache_directory().is_dir():
        pytest.skip("official cache has not been downloaded")
    assert verify_cache(problem)["seeds"] == list(range(150))


def test_cache_preflight_rejects_lite_missing_or_ambiguous_cache(tmp_path):
    with pytest.raises(RuntimeError, match="missing or ambiguous"):
        verify_cache("ahc039", tmp_path)
    directory = tmp_path / "public_inputs_150"
    directory.mkdir()
    (directory / "ahc039_lite.json").write_text('{"lite_version": true}')
    with pytest.raises(RuntimeError, match="missing or ambiguous"):
        verify_cache("ahc039", tmp_path)


@pytest.mark.parametrize("name", ["ahc039", "ahc058"])
@pytest.mark.parametrize("source", ["archive", "cached"])
def test_setup_materializes_and_preflight_verifies_case_inputs(monkeypatch, tmp_path, name, source):
    import hashlib
    import zipfile
    from evaluation import ahc_assets, ahc_setup

    inputs = [f"seed {index}\nexact input bytes\n" for index in range(150)]
    assets = {
        f"public_inputs_150/{name}_fixture.json": json.dumps({
            "problem_id": name, "lite_version": False,
            "public_seeds": list(range(150)), "inputs": inputs}).encode(),
        f"tester_binaries/{name}_tester": b"fixture tester",
    }
    archive = tmp_path / "cache.zip"
    with zipfile.ZipFile(archive, "w") as output:
        for relative, content in assets.items():
            output.writestr("cache/" + relative, content)
    manifest = {"archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "problems": {name: {"files": {
                    relative: hashlib.sha256(content).hexdigest() for relative, content in assets.items()}}}}
    (tmp_path / "cache_manifest.json").write_text(json.dumps(manifest))
    cache = tmp_path / "cache"
    monkeypatch.setattr(ahc_assets, "SOURCE", tmp_path)
    monkeypatch.setattr(ahc_setup, "SOURCE", tmp_path)
    monkeypatch.setattr(ahc_setup, "verify_sources", lambda: None)
    monkeypatch.setenv("ALE_BENCH_CACHE", str(cache))
    if source == "cached":
        for relative, content in assets.items():
            path = cache / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            path.chmod(0o755)
        with pytest.raises(RuntimeError, match="case input missing"):
            verify_cache(name)
        ahc_setup.prepare_cache(cached=True)
    else:
        ahc_setup.prepare_cache(archive)
    assert verify_cache(name)["seeds"] == list(range(150))
    directory = cache / "public_inputs_150" / f"{name}_inputs"
    assert len(list(directory.glob("*_input.txt"))) == 150
    for index, expected in enumerate(inputs):
        assert (directory / f"{name}_{index:06d}_input.txt").read_bytes() == expected.encode()
    path = directory / f"{name}_000149_input.txt"
    for corrupt in (False, True):
        if corrupt:
            path.write_text("changed seed data\n")
        else:
            path.unlink()
        with pytest.raises(RuntimeError, match="case input missing or differs"):
            verify_cache(name)
        ahc_setup.prepare_cache(cached=True)
        assert path.read_bytes() == inputs[149].encode()
        verify_cache(name)
    # A repair must never trust a modified source JSON, even if it still parses.
    original = cache / f"public_inputs_150/{name}_fixture.json"
    original.write_bytes(original.read_bytes() + b"\n")
    with pytest.raises(RuntimeError, match="cache checksum mismatch"):
        ahc_setup.prepare_cache(cached=True)


def test_resume_requires_same_benchmark_and_export_is_cpp(tmp_path):
    from experiment_io import save_final_summary
    identity = {"benchmark": {"revision": "pinned"}, "tools": {}, "dependencies": {}, "python": "/old/env_cpp/bin/python3"}
    record_identity(tmp_path, identity)
    record_identity(tmp_path, {**identity, "python": "/new/env_cpp/bin/python3"})
    with pytest.raises(RuntimeError, match="benchmark changed"):
        record_identity(tmp_path, {**identity, "benchmark": {"revision": "changed"}})
    save_final_summary(tmp_path, 1, "int main(){}", 0, best_raw_score=1500, source_extension=".cpp")
    assert (tmp_path / "best_code.cpp").read_text() == "int main(){}"
    assert not (tmp_path / "best_code.py").exists()


def test_archive_seed_units_and_checkpoint_round_trip():
    from search.sampler import make_sampler
    cfg = load_config("ahc039")
    problem = get_problem("ahc039", cfg)
    kwargs = dict(parent_selection="puct", problem_name="ahc039", seed_states=problem.seed_states(),
                  seed_timestep=-1, num_seeds=8)
    sampler = make_sampler(**kwargs)
    seed = sampler.sample_states(8)[0]
    assert seed.timestep == -1 and seed.raw_score == 3755.4
    assert sampler._search_value(seed) == 3755.4
    restored = make_sampler(**kwargs)
    restored.load_state_dict(sampler.state_dict())
    assert restored.state_dict() == sampler.state_dict()


def test_worker_transport_and_watchdog_use_real_child_processes(monkeypatch, tmp_path):
    from evaluation.ahc_worker import run_job
    script = tmp_path / "fake_evaluator.py"
    script.write_text(
        "import json,sys,time\nfrom pathlib import Path\n"
        "request=json.loads(Path(sys.argv[1]).read_text())\n"
        "if request['code']=='hang': time.sleep(60)\n"
        "Path(sys.argv[2]).write_text(json.dumps({'case_results': []}))\n")
    original = subprocess.Popen
    children = []

    def launch(command, **kwargs):
        process = original([sys.executable, str(script), command[4], command[5]], **kwargs)
        children.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", launch)
    identity = {"benchmark": {"problem": "ahc039"}}
    response = run_job({"problem": "ahc039", "code": "valid", "timeout_s": 10}, "unused", tmp_path, identity)
    assert response == {"result": {"case_results": [], "identity": identity}}
    response = run_job({"problem": "ahc039", "code": "hang", "timeout_s": 0.2}, "unused", tmp_path, identity)
    assert response["timeout"] is True
    assert all(child.poll() is not None for child in children)
    assert not list(tmp_path.glob("candidate-*"))


def test_driver_exit_preserves_actual_stderr_without_killing_the_service(monkeypatch, tmp_path):
    from evaluation.ahc_worker import run_job
    original = subprocess.Popen

    def launch(command, **kwargs):
        return original([sys.executable, "-c",
                         "import sys; sys.stderr.write('Address already in use\\n'); sys.exit(1)"], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)
    response = run_job({"problem": "ahc058", "code": "valid", "timeout_s": 10}, "unused", tmp_path,
                       {"benchmark": {"problem": "ahc058"}})
    assert response["driver_failed"] is True
    assert "exit 1" in response["error"] and "Address already in use" in response["error"]


@pytest.mark.parametrize("ephemeral", [(32768, 60999), (10000, 50000), (20000, 65535)])
def test_ray_worker_ports_do_not_overlap_ephemeral_connections(tmp_path, ephemeral):
    from evaluation.ahc_ray import worker_port_range
    path = tmp_path / "ip_local_port_range"
    path.write_text(f"{ephemeral[0]} {ephemeral[1]}")
    first, last = worker_port_range(path)
    assert 1024 <= first <= last <= 65535
    assert last < ephemeral[0] or first > ephemeral[1]
    assert last - first >= 1023


def test_owned_ray_head_receives_explicit_ports_and_is_cleaned_up(monkeypatch, tmp_path):
    import ray
    from ray._private import node
    from evaluation import ahc_ray

    events = []

    class Head:
        def __init__(self, parameters, **options):
            assert parameters.min_worker_port == 10000 and parameters.max_worker_port == 32767
            assert parameters.num_cpus == 212 and parameters.num_gpus == 0
            assert options == dict(head=True, shutdown_at_exit=True, spawn_reaper=True)
            self.address_info = {"gcs_address": "owned-head"}
            events.append("head")

        def kill_all_processes(self, **options):
            events.append("stop head")

    def connect(**options):
        assert options == dict(address="owned-head", log_to_driver=False)
        events.append("connect")
        return SimpleNamespace(address_info={"gcs_address": "owned-head"})

    monkeypatch.setattr(node, "Node", Head)
    monkeypatch.setattr(ray, "init", connect)
    monkeypatch.setattr(ray, "shutdown", lambda: events.append("disconnect"))
    monkeypatch.setattr(ahc_ray, "worker_port_range", lambda: (10000, 32767))
    with pytest.raises(RuntimeError, match="service stopped"):
        with ahc_ray.ray_pool(212, tmp_path) as address:
            assert address == "owned-head"
            raise RuntimeError("service stopped")
    assert events == ["head", "connect", "disconnect", "stop head"]


def test_client_json_transport(tmp_path):
    # Use /tmp to stay inside the Unix socket path limit on macOS.
    import tempfile
    with tempfile.TemporaryDirectory(prefix="ahc-test-") as directory:
        path = str(Path(directory) / "worker.sock")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(path)
            listener.listen()
            seen = []

            def reply():
                connection, _ = listener.accept()
                with connection:
                    seen.append(receive(connection))
                    send(connection, {"result": {"case_results": []}})

            thread = threading.Thread(target=reply)
            thread.start()
            client = AHCEvaluator.__new__(AHCEvaluator)
            client.closed = False
            client.process = SimpleNamespace(poll=lambda: None)
            client.socket_path = path
            client.budget_s = 10
            client.eval_cpus = 4
            assert client.evaluate("ahc039", "int main(){}", 10) == {"case_results": []}
            thread.join(timeout=5)
            assert seen == [{"problem": "ahc039", "code": "int main(){}", "timeout_s": 10,
                             "budget_s": 10, "eval_cpus": 4}]


@pytest.mark.skipif(os.environ.get("TTT_TEST_AHC_RAY") != "1", reason="starts a local two-CPU Ray pool")
def test_ray_pool_accepts_separate_candidate_driver(monkeypatch):
    import tempfile
    import uuid
    import ray
    from ray._private import ray_constants
    from evaluation import ahc_worker

    assert not ray.is_initialized()
    # Exercise Linux's address resolution on macOS too: otherwise Ray keeps
    # loopback addresses there and silently hides the production failure.
    monkeypatch.setenv("RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER", "1")
    monkeypatch.setattr(ray_constants, "ENABLE_RAY_CLUSTER", True)
    monkeypatch.setenv("RAY_ADDRESS", "127.0.0.1:1")  # Must not attach elsewhere.
    monkeypatch.setenv("TTT_AHC_OWNER", uuid.uuid4().hex)
    monkeypatch.setenv("ALE_BENCH_CACHE", str(ROOT / ".runtime" / "ahc" / "cache"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    # This regression needs real Ray processes, not the Linux-only C++ tools.
    monkeypatch.setattr(ahc_worker, "initialize_worker_cpu_affinity", lambda ids: None)
    monkeypatch.setattr(ahc_worker, "_watch_parent", lambda *args: None)
    monkeypatch.setattr(ahc_worker.sys, "stdin", SimpleNamespace(fileno=lambda: 0))
    identity = {"benchmark": {"problem": "ahc039"}}
    monkeypatch.setattr(ahc_worker, "require_environment", lambda problem: identity)

    def exercise_candidate(server):
        # Use the real handler, subprocess driver and advertised GCS address.
        # Empty source returns before compilation, but only after ray.init.
        client, connection = socket.socketpair()
        with client, connection:
            client.settimeout(60)
            send(client, {"problem": "ahc039", "code": "", "timeout_s": 45})
            server.RequestHandlerClass(connection, None, server)
            response = receive(client)
        assert "result" in response, response
        assert response["result"]["msg"] == "Invalid code: empty or missing"
        assert response["result"]["identity"] == identity
        # Confirm that the pool can also schedule work on a separate process.
        task = ray.remote(num_cpus=1)(lambda: os.getpid())
        assert ray.get(task.remote(), timeout=20) != os.getpid()

    monkeypatch.setattr(ahc_worker.socketserver.ThreadingUnixStreamServer,
                        "serve_forever", exercise_candidate)
    with tempfile.TemporaryDirectory(prefix="ahc-ray-test-", dir="/tmp") as directory:
        ahc_worker.serve({"cpu_ids": [0, 1], "eval_cpus": 2, "workers": 1,
                          "problem": "ahc039", "cache": os.environ["ALE_BENCH_CACHE"],
                          "directory": directory})
    assert not ray.is_initialized()


@pytest.mark.skipif(os.environ.get("TTT_TEST_AHC_LINUX") != "1", reason="requires provisioned Linux x86_64 evaluator")
@pytest.mark.parametrize("name", ["ahc039", "ahc058"])
def test_real_linux_compiler_and_150_cases(name):
    from evaluation.ahc import check_environment, get_evaluator
    cfg = load_config(name)
    check_environment(cfg["eval_python"], name)
    cfg["local_eval_workers"] = 1
    problem = get_problem(name, cfg)
    problem._evaluator = get_evaluator(cfg)
    code = ('#include <iostream>\nint main(){std::cout << "4\\n0 0\\n100000 0\\n100000 100000\\n0 100000\\n";}'
            if name == "ahc039" else '#include <iostream>\nint main(){for(int i=0;i<500;i++)std::cout<<"-1\\n";}')
    result = problem.compute_reward(f"```cpp\n{code}\n```", ParentContext(), 8000)
    assert result.valid, result.msg
    assert len(result.metrics["ahc_case_results"]) == 150
    assert result.raw_score >= 0
    bad = problem.compute_reward("```cpp\nint main(){ invalid syntax }\n```", ParentContext(), 8000)
    assert not bad.valid and bad.reward == 0 and bad.failure_kind == "code"


BEST_MEAN = 5183159.093333334
BEST_SUM = 777473864
REFERENCE_MEAN = 848414228 / 150


def test_sum_and_live_message_preserve_valid_mean_score():
    assert total_from_mean(BEST_MEAN) == BEST_SUM
    assert "sum=777,473,864" in format_score(BEST_MEAN)
    assert total_from_mean(None) is None
    assert total_from_mean(float("nan")) is None
    tree = ast.parse((ROOT / "orchestrator.py").read_text())
    node = next(node for node in tree.body if getattr(node, "name", "") == "_advance_live_best_raw")
    namespace = {"math": math}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "orchestrator.py", "exec"), namespace)
    advance = namespace["_advance_live_best_raw"]
    problem = SimpleNamespace(name="ahc058", maximize=True, metric_name="performance")
    value, message = advance(SimpleNamespace(valid=True, raw_score=BEST_MEAN), None, problem)
    assert value == BEST_MEAN
    assert "avg=5,183,159.093333334" in message and "sum=777,473,864" in message
    assert advance(SimpleNamespace(valid=False, raw_score=9e9), value, problem) == (value, None)
    assert advance(SimpleNamespace(valid=True, raw_score=1), value, problem) == (value, None)


def test_result_backfill_preserves_history_and_is_idempotent(tmp_path):
    summary = {"result_metric_name": "performance", "result_maximize": True,
               "step_best_raw_score": BEST_MEAN, "best_seen_raw_score": BEST_MEAN,
               "step_best_reward": BEST_MEAN / 3e6, "best_seen_reward": BEST_MEAN / 3e6,
               "best_seen_step": 3, "completed": True}
    path = append_step_result(tmp_path, 2, summary)
    append_step_result(tmp_path, 3, summary)
    original_lines = path.read_text().splitlines()
    summary.update(step_totals(summary))
    save_step_summary(tmp_path, 3, summary)
    append_step_result(tmp_path, 3, summary, replace_existing=True)
    once = path.read_bytes()
    append_step_result(tmp_path, 3, summary, replace_existing=True)
    assert path.read_bytes() == once
    lines = path.read_text().splitlines()
    assert len(lines) == 2 and lines[0] == original_lines[0]
    assert lines[1].startswith(original_lines[1] + "\t")
    assert "best_seen_sum_score=777473864" in lines[1]
    saved = json.loads((tmp_path / "step03/step03.summary.json").read_text())
    assert saved["completed"] and saved["best_seen_raw_score"] == BEST_MEAN


@pytest.mark.parametrize("units,filename", [("mean", "best_so_far.pdf"), ("sum", "best_so_far_sum.pdf")])
def test_plot_uses_valid_history_and_latest_resumed_reference(tmp_path, monkeypatch, units, filename):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    config = {"problem": "ahc058", "target": 6500000, "target_print": 6500000,
              "groups_per_step": 12, "group_size": 20}
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "setting.log").write_text(
        f"Print/SOTA target: 6500000\nPrint/SOTA target: {REFERENCE_MEAN}\n")
    for step, score, valid in ((0, 4e6, True), (1, BEST_MEAN, True), (2, 9e9, False), (3, 7e6, True)):
        folder = tmp_path / f"step{step:02d}"
        folder.mkdir()
        (folder / f"step{step:02d}_group0_rollout0.meta.json").write_text(json.dumps(
            {"step": step, "raw_score": score, "valid": valid}))
        (folder / f"step{step:02d}.parents.json").write_text(json.dumps(
            {"rollout_config": {"groups_per_step": 12, "group_size": 60 if step >= 2 else 20}}))
    saved_figures = []
    original = Figure.savefig

    def capture(self, *args, **kwargs):
        saved_figures.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    assert _display_target(config, tmp_path) == REFERENCE_MEAN
    result = plot_best_curve(tmp_path, max_step=2, ahc_score=units)
    assert result.name == filename and result.read_bytes().startswith(b"%PDF")
    axis = saved_figures[-1].axes[0]
    expected = [600000000, BEST_SUM, BEST_SUM] if units == "sum" else [4e6, BEST_MEAN, BEST_MEAN]
    assert list(axis.lines[0].get_ydata()) == expected
    reference = 848414228 if units == "sum" else REFERENCE_MEAN
    assert list(axis.lines[2].get_ydata()) == [reference, reference]
    assert axis.get_ylim()[1] == reference
    assert "12 groups × 60" in config_caption(tmp_path, 2, "score", True, max_step=2)
    assert "12 groups × 20" in config_caption(tmp_path, 2, "score", True, max_step=1)


def test_automatic_ahc_plotting_schedules_both_units(tmp_path, monkeypatch):
    scheduled = []
    monkeypatch.setattr(StepPlotter, "_refresh", lambda self, step, scripts: scheduled.append((step, scripts)))
    plotter = StepPlotter(tmp_path, "ahc058")
    plotter.submit(4)
    plotter.close()
    assert scheduled == [(4, [("analysis.plot_erdos_best_curve", []),
                             ("analysis.plot_erdos_best_curve", ["--ahc-score", "sum"]),
                             ("analysis.plot_parent_tree", [])])]


def test_explicit_resume_applies_new_budget_and_reference_only(monkeypatch, tmp_path):
    launch_cfg = yaml.safe_load((ROOT / "configs/ahc058.yaml").read_text())
    monkeypatch.setenv("AVAILABLE_GPUS", "6,7")
    monkeypatch.setenv("TTT_LOCAL_EVAL_CPU_IDS", "0,1,2,3")
    monkeypatch.delenv("TTT_SUPERVISOR_CONFIG_SNAPSHOT", raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(256)), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda *args: None, raising=False)
    monkeypatch.setattr(configuration, "generation_cpu_ids", lambda *args, **kwargs: [])
    monkeypatch.setattr(gpu_runtime, "query_gpu_memory", lambda: {})
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--config", str(ROOT / "configs/ahc058.yaml")])
    _, saved = configuration.load_config()
    saved.update(group_size=20, target_print=6500000, learning_rate=1e-5,
                 budget_s=4, sandbox_timeout_s=530, local_eval_workers=140,
                 evaluation_backend="shared", evaluation={"local": False, "nibi": [], "vulcan": []})
    snapshot = json.dumps(saved)
    (tmp_path / "config.json").write_text(snapshot)
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--resume", str(tmp_path)])
    resumed, _ = configuration.load_config()
    assert (resumed.groups_per_step, resumed.group_size) == (
        launch_cfg["groups_per_step"], launch_cfg["group_size"])
    assert resumed.evaluation_backend == "local" and resumed.available_gpu_ids == "6,7"
    for field in ("local_eval_workers", "budget_s", "sandbox_timeout_s", "eval_cpus"):
        assert getattr(resumed, field) == launch_cfg[field]
    assert pool_layout(range(224), resumed.local_eval_workers, resumed.eval_cpus,
                       resumed.groups_per_step * resumed.group_size)["workers"] == launch_cfg["local_eval_workers"]
    assert resumed.target_print == launch_cfg["target_print"] == REFERENCE_MEAN
    assert resumed.target == 6500000 and resumed.learning_rate == 1e-5
    assert resumed.rollout_prompt_revision == saved["rollout_prompt_revision"]
    assert (tmp_path / "config.json").read_text() == snapshot


def test_phase1_budget_is_the_pinned_upstream_value_for_each_task():
    from generation.short_context import PHASE1_CONTEXT, PHASE1_CONTEXT_BY_PROBLEM, phase1_budget
    from models.coder_profiles import _resolve_coder_token_limits

    # examples/ahc/env.py: ahc039 first, then ahc058. Other tasks keep the default.
    pinned = re.findall(r"phase1_max_tokens=(\d+)", (SOURCE / "env.py").read_text())
    assert pinned == ["22000", "25000"]
    assert PHASE1_CONTEXT_BY_PROBLEM == {"ahc039": 22_000, "ahc058": 25_000}
    assert PHASE1_CONTEXT == 26_000
    assert phase1_budget(2_000) == 24_000 and phase1_budget(2_000, 22_000) == 20_000
    with pytest.raises(ValueError, match="phase1_max_tokens 22000"):
        phase1_budget(22_000, 22_000)
    for problem, expected in (("ahc039", 22_000), ("ahc058", 25_000), ("erdos", None), ("ac1", None)):
        merged = {"problem": problem, "context_short": True, "phase1_context": 1}
        _resolve_coder_token_limits(merged)
        assert merged.get("phase1_context") == expected
        assert merged["max_seq_length"] == merged["max_new_tokens"] == 32_768
    merged = {"problem": "ahc039", "context_short": False, "phase1_context": 1,
              "max_seq_length": 7, "max_new_tokens": 7}
    _resolve_coder_token_limits(merged)
    assert "phase1_context" not in merged
    for name in ("ahc039", "ahc058"):
        assert load_config(name)["context_short"] is True


@pytest.mark.parametrize("limit,expected", [(None, 26_000), (22_000, 22_000), (25_000, 25_000)])
def test_two_phase_sampling_leaves_the_rest_of_the_context_for_the_answer(limit, expected):
    import asyncio
    from generation.short_context import CONTEXT_BUFFER, CONTEXT_WINDOW, complete_short_context

    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return [7] if text == "<|return|>" else [8, 9]

    prompt, calls = [1] * 3_000, []

    async def sample(ids, budget):
        calls.append((len(ids), budget))
        return ([5] * budget if len(calls) == 1 else [6, 7]), None

    tokens, _, span = asyncio.run(complete_short_context(Tokenizer(), prompt, sample, limit))
    thinking = expected - len(prompt)
    prefix = expected + 2  # prompt + exhausted thinking + the injected final-channel marker
    assert calls == [(len(prompt), thinking), (prefix, CONTEXT_WINDOW - prefix - CONTEXT_BUFFER)]
    assert span == (thinking, thinking + 2) and tokens[-2:] == [6, 7]


def fake_driver(tmp_path, body):
    interpreter = tmp_path / f"driver-python-{len(list(tmp_path.glob('driver-python-*')))}"
    # Invoked as: python -m evaluation.ahc_direct REQUEST RESULT
    interpreter.write_text("#!/bin/sh\n" + body)
    interpreter.chmod(0o755)
    return str(interpreter)


def test_direct_evaluator_returns_cases_and_removes_its_scratch(tmp_path, monkeypatch):
    from evaluation.ahc import AHCDirectEvaluator
    monkeypatch.setenv("ALE_BENCH_CACHE", str(tmp_path / "cache"))
    python = fake_driver(tmp_path, 'cp "$3" "$3.seen"\nmv "$3.seen" "$(dirname "$4")/../seen.json"\n'
                                   'echo "$CUDA_VISIBLE_DEVICES|$ALE_BENCH_CACHE" > "$(dirname "$4")/../env"\n'
                                   'echo \'{"case_results": []}\' > "$4"\n')
    scratch = tmp_path / "scratch" / "ttt-ahc-token"
    evaluator = AHCDirectEvaluator(python, budget_s=2, scratch=scratch)
    assert evaluator.evaluate("ahc039", "int main(){}", 30) == {"case_results": []}
    assert json.loads((tmp_path / "scratch" / "seen.json").read_text()) == {
        "problem": "ahc039", "code": "int main(){}", "budget_s": 2,
        "cache": str((tmp_path / "cache").resolve()), "scratch": str(scratch / "work")}
    assert (tmp_path / "scratch" / "env").read_text() == f"|{(tmp_path / 'cache').resolve()}\n"
    assert not scratch.exists()


def test_direct_evaluator_reports_driver_errors_and_its_watchdog(tmp_path):
    from evaluation.ahc import AHCDirectEvaluator, AHCDriverError
    scratch = tmp_path / "ttt-ahc-token"
    broken = AHCDirectEvaluator(fake_driver(tmp_path, "echo 'g++-12: not found' >&2\nexit 3\n"),
                                budget_s=2, scratch=scratch)
    with pytest.raises(AHCDriverError, match=r"exit 3\)\n.*g\+\+-12: not found"):
        broken.evaluate("ahc058", "int main(){}", 30)
    assert not scratch.exists()
    silent = AHCDirectEvaluator(fake_driver(tmp_path, "exit 0\n"), budget_s=2, scratch=scratch)
    with pytest.raises(AHCDriverError, match="exit 0"):
        silent.evaluate("ahc058", "int main(){}", 30)
    stuck = AHCDirectEvaluator(fake_driver(tmp_path, "exec sleep 60\n"), budget_s=2, scratch=scratch)
    with pytest.raises(TimeoutError, match="0.2s infrastructure watchdog"):
        stuck.evaluate("ahc058", "int main(){}", 0.2)
    assert not scratch.exists()
    problem = get_problem("ahc058", load_config("ahc058"))
    problem._evaluator = stuck
    timed_out = problem.compute_reward("```cpp\nint main(){}\n```", ParentContext(), 0.2)
    assert timed_out.failure_kind == "timeout" and timed_out.reward == 0 and not timed_out.valid
    problem._evaluator = broken
    failed = problem.compute_reward("```cpp\nint main(){}\n```", ParentContext(), 30)
    assert failed.failure_kind == "infrastructure" and failed.metrics == {"ahc_driver_failed": True}


def test_a_long_compiler_error_stays_far_below_the_evaluator_message_limit():
    from dataclasses import asdict
    from evaluation.ahc_reporting import MESSAGE_LIMIT, case_records
    from evaluation.shared_service import MAX_MESSAGE_BYTES, canonical

    class Case:  # upstream CaseResult: the same object for all 150 cases after a failed compile
        def __init__(self, **fields):
            self.fields = fields

        def model_dump(self, mode, exclude):
            assert mode == "json" and exclude == {"input_str", "output_str", "error_str"}
            return dict(self.fields)

    error = "Failed to compile the code.\nStandard error:\n" + "Main.cpp:1:4: error: stray '`' in program\n" * 13000
    failed = Case(judge_result="COMPILATION_ERROR", message=error, absolute_score=0,
                  execution_time=0.0, memory_usage=0)
    assert len(canonical([failed.fields] * 150)) > MAX_MESSAGE_BYTES  # what stopped the AHC039 run
    records = case_records([failed] * 150)
    assert all(record["message"].startswith(error[:MESSAGE_LIMIT]) for record in records)
    assert records[0]["message"].endswith(f"[{len(error) - MESSAGE_LIMIT} more characters omitted]")
    assert all(len(record["message"]) < MESSAGE_LIMIT + 60 for record in records)
    result = get_problem("ahc039", load_config("ahc039")).score({"case_results": records})
    assert result.failure_kind == "code" and result.reward == 0 and not result.valid
    assert result.metrics["ahc_status_counts"] == {"COMPILATION_ERROR": 150}
    assert len(canonical({"ok": {"reward": asdict(result)}})) < MAX_MESSAGE_BYTES // 100
    short = Case(judge_result="ACCEPTED", message="", absolute_score=7, execution_time=1.5, memory_usage=9)
    assert case_records([short]) == [short.fields]


def test_direct_driver_keeps_every_temporary_file_in_its_scratch(monkeypatch, tmp_path):
    import tempfile
    from evaluation import ahc_direct
    shared = tmp_path / "suite-evaluation-tmp"
    shared.mkdir()
    monkeypatch.setenv("TMPDIR", str(shared))
    monkeypatch.setenv("ALE_BENCH_CACHE", "")
    monkeypatch.setattr(tempfile, "tempdir", None)
    seen = []

    def run_candidate(request, scratch):
        seen.append(Path(tempfile.mkdtemp()))  # upstream's copy of the problem files
        seen.append(Path(os.environ["TMPDIR"]))  # inherited by the compiler
        return {"case_results": []}

    monkeypatch.setattr(ahc_direct, "run_candidate", run_candidate)
    scratch = tmp_path / "ttt-ahc-token" / "work"
    request, result = tmp_path / "request.json", tmp_path / "result.json"
    request.write_text(json.dumps({"cache": str(tmp_path / "cache"), "scratch": str(scratch)}))
    monkeypatch.setattr(sys, "argv", ["ahc_direct", str(request), str(result)])
    ahc_direct.main()
    assert seen[0].parent == scratch and seen[1] == scratch
    assert json.loads(result.read_text()) == {"case_results": []}
    assert not scratch.exists() and not list(shared.iterdir())


@pytest.mark.parametrize("name,budget", [("ahc039", 2), ("ahc058", 2), ("ahc039", 3.5)])
def test_direct_driver_runs_upstreams_sequential_branch(monkeypatch, tmp_path, name, budget):
    ray = pytest.importorskip("ray")
    import tempfile
    from evaluation import ahc_direct
    # run_candidate replaces these for its one-shot process; restore them here.
    monkeypatch.setattr(ray, "is_initialized", ray.is_initialized)
    monkeypatch.setattr(ray, "init", lambda **kwargs: pytest.fail("the direct driver must not start Ray"))
    monkeypatch.setattr(tempfile, "mkdtemp", tempfile.mkdtemp)
    cache = tmp_path / "cache"
    (cache / "tester_binaries").mkdir(parents=True)
    (cache / "tester_binaries" / f"{name}_tester").touch()
    monkeypatch.setenv("ALE_BENCH_CACHE", str(cache))
    ray.is_initialized = lambda: True  # as the driver does, before upstream's import-time ray.init()
    from examples.ahc.lib import eval_task
    from examples.ahc.lib.result import CaseResult, JudgeResult
    from examples.ahc.lib.tool_wrappers import case_runner

    cases, directories = [], []

    def run_case(*args, **kwargs):
        cases.append((args[0], args[1], args[4]))  # problem, time limit, case index
        directories.append(tempfile.mkdtemp(prefix="ahc_local_", dir="/tmp"))
        accepted = len(cases) < 4
        return CaseResult(judge_result=JudgeResult.ACCEPTED if accepted else JudgeResult.TIME_LIMIT_EXCEEDED,
                          message="", absolute_score=100 if accepted else 0,
                          execution_time=0.01, memory_usage=1024)

    monkeypatch.setattr(eval_task, "load_cached_public_inputs", lambda **kwargs: ["input"] * 150)
    monkeypatch.setattr(case_runner, "run_compile_container", lambda *args, **kwargs: None)
    monkeypatch.setattr(case_runner, "case_iter_func", run_case)
    monkeypatch.setattr(ray, "remote", lambda **kwargs: pytest.fail("no Ray task may be created"))
    scratch = tmp_path / "work"
    scratch.mkdir()
    output = ahc_direct.run_candidate({"problem": name, "code": "int main(){}", "budget_s": budget}, scratch)
    # Upstream stops at the first failed case and scores the rest as zero.
    assert cases == [(name, budget, index) for index in range(4)]
    statuses = [case["judge_result"] for case in output["case_results"]]
    assert len(statuses) == 150 == output["num_public_cases"]
    assert statuses.count("ACCEPTED") == 3 and statuses.count("TIME_LIMIT_EXCEEDED") == 1
    assert statuses.count("INTERNAL_ERROR") == 146
    assert sum(case["absolute_score"] for case in output["case_results"]) == 300
    # Upstream's per-case /tmp directories land in the candidate's scratch.
    assert all(Path(directory).parent == scratch for directory in directories)


@pytest.mark.skipif(os.environ.get("TTT_TEST_AHC_LINUX") != "1", reason="requires provisioned Linux x86_64 evaluator")
@pytest.mark.parametrize("name", ["ahc039", "ahc058"])
def test_real_direct_evaluator_compiles_and_runs_150_cases(name, tmp_path, monkeypatch):
    from evaluation.ahc import AHCDirectEvaluator, check_environment, scratch_root
    from evaluation.ahc_reporting import MESSAGE_LIMIT
    cfg = load_config(name)
    check_environment(cfg["eval_python"], name)
    scratch = scratch_root() / f"ttt-ahc-test-{os.getpid()}-{name}"
    before = set(Path("/tmp").glob("ahc_local_*"))
    shared = tmp_path / "suite-evaluation-tmp"
    shared.mkdir()
    monkeypatch.setenv("TMPDIR", str(shared))
    problem = get_problem(name, cfg)
    problem._evaluator = AHCDirectEvaluator(cfg["eval_python"], budget_s=cfg["budget_s"], scratch=scratch)
    code = ('#include <iostream>\nint main(){std::cout << "4\\n0 0\\n100000 0\\n100000 100000\\n0 100000\\n";}'
            if name == "ahc039" else '#include <iostream>\nint main(){for(int i=0;i<500;i++)std::cout<<"-1\\n";}')
    result = problem.compute_reward(f"```cpp\n{code}\n```", ParentContext(), cfg["sandbox_timeout_s"])
    assert result.valid, result.msg
    assert len(result.metrics["ahc_case_results"]) == 150
    assert result.metrics["ahc_status_counts"] == {"ACCEPTED": 150}
    bad = problem.compute_reward("```cpp\nint main(){ invalid syntax }\n```", ParentContext(), cfg["sandbox_timeout_s"])
    assert not bad.valid and bad.reward == 0 and bad.failure_kind == "code"
    assert bad.metrics["ahc_status_counts"] == {"COMPILATION_ERROR": 150}
    # Thousands of compiler errors, repeated for all 150 cases, once stopped a run.
    noisy = problem.compute_reward("```cpp\nint main(){ " + "`" * 4000 + " }\n```", ParentContext(),
                                   cfg["sandbox_timeout_s"])
    assert noisy.failure_kind == "code" and noisy.metrics["ahc_status_counts"] == {"COMPILATION_ERROR": 150}
    assert all("stray" in case["message"] and len(case["message"]) < MESSAGE_LIMIT + 60
               for case in noisy.metrics["ahc_case_results"])
    slow = problem.compute_reward("```cpp\nint main(){ for(;;); }\n```", ParentContext(), cfg["sandbox_timeout_s"])
    assert slow.failure_kind == "timeout" and slow.metrics["ahc_status_counts"]["TIME_LIMIT_EXCEEDED"] == 1
    assert not scratch.exists() and set(Path("/tmp").glob("ahc_local_*")) == before
    assert not list(shared.iterdir())  # nothing is left in the suite's shared temporary directory
