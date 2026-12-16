"""Shared CPU ownership, admission, recovery and launch/evaluator compatibility."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import pytest
import yaml

from evaluation import shared_service
from evaluation.ahc import AHCConnection
from evaluation.shared_client import SharedEvaluator, rpc
from evaluation.shared_service import SharedQueue, SharedServer, execute_payload
from evaluation.weighted_queue import WeightedQueue
from problems.base import ParentContext, RewardResult
from runtime.evaluation_config import configure_evaluation
from runtime.run_b300_suite import ROOT, build_plan, parser


def settings():
    return {"erdos": {"eval_cpus": 2, "budget_s": 1100, "sandbox_timeout_s": 1200,
                      "local_eval_workers": 110},
            "ahc039": {"eval_cpus": 1, "budget_s": 10, "sandbox_timeout_s": 530,
                       "local_eval_workers": 139, "eval_python": sys.executable}}


def payload(name, configs=None):
    return {"config": {"problem": name, **(configs or settings())[name]},
            "text": "candidate", "parent": {}, "final_answer": None}


def eventually(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            pytest.fail("Timed out waiting for scheduler progress")
        time.sleep(0.005)


class Process:
    returncode = None

    def poll(self):
        return self.returncode


@pytest.fixture
def queues(monkeypatch, tmp_path):
    instances = []

    def reap(token, process=None):
        if process is not None:
            process.returncode = -9

    monkeypatch.setattr(shared_service, "stop_job", reap)

    def make(cpus=200, configs=None, directory=None, threaded=False):
        launched = {}

        def launch(row, allocation):
            process = Process()
            launched[row["sequence"]] = (dict(row), tuple(allocation), process)
            return process

        queue = WeightedQueue(directory or tmp_path / str(len(instances)), range(cpus), configs or settings(),
                              launch=launch, start_dispatch=threaded)
        queue.launched = launched
        instances.append(queue)
        return queue

    yield make
    for queue in reversed(instances):
        if not queue.lock_file.closed:
            queue.close()


def schedule(queue):
    with queue.condition:
        queue._schedule()


def complete(queue, sequence):
    (queue.directory / f"job-{sequence}.result.json").write_text(json.dumps({
        "reward": asdict(RewardResult(reward=1, valid=True))}))
    queue.launched[sequence][2].returncode = 0
    schedule(queue)


def test_two_cpu_jobs_use_exactly_200_and_queue_excess(queues):
    cfg = {"erdos": settings()["erdos"]}
    queue = queues(configs=cfg)
    for index in range(110):
        queue.submit("erdos", str(index), payload("erdos", cfg))
    schedule(queue)
    allocations = [allocation for _, allocation, _ in queue.launched.values()]
    assert len(allocations) == 100
    assert all(len(allocation) == 2 for allocation in allocations)
    assert len({cpu for allocation in allocations for cpu in allocation}) == 200
    assert queue.health()["queued"] == 10
    complete(queue, min(queue.active))
    assert len(queue.active) == 100
    assert queue.health()["queued"] == 9


def test_ahc_headroom_is_available_until_task_retires(queues):
    queue = queues()
    for index in range(110):
        queue.submit("erdos", str(index), payload("erdos"))
    schedule(queue)
    assert queue.health()["erdos_running"] == 96
    assert queue.health()["free_cpu_count"] == 8
    queue.submit("ahc039", "0", payload("ahc039"))
    schedule(queue)
    assert queue.health()["ahc_running"] == 1
    queue.cancel("ahc039")
    queue.retire_task("ahc039")
    schedule(queue)
    assert queue.health()["erdos_running"] == 100
    assert queue.health()["free_cpu_count"] == 0


def test_case_concurrency_is_separate_from_candidate_cap_and_watchdog(queues):
    cfg = {"ahc039": settings()["ahc039"]}
    queue = queues(configs=cfg)
    for index in range(139):
        queue.submit("ahc039", str(index), payload("ahc039", cfg))
    schedule(queue)
    assert queue.health()["ahc_running"] == 3
    assert queue.health()["queued"] == 136
    waiting = queue.states("ahc039", ["138"])["138"]
    assert waiting["state"] == "queued" and "deadline" not in waiting
    row = queue.db.execute("SELECT started FROM jobs WHERE identity='138'").fetchone()
    assert row[0] is None
    queue.thread.start()
    tokens = list(queue.tokens)
    with ThreadPoolExecutor(max_workers=200) as threads:
        requests = [threads.submit(queue.cpu_lease, tokens[i % 3], str(i), os.getpid()) for i in range(200)]
        assigned = [request.result(timeout=10)["cpu"] for request in requests]
    assert len(set(assigned)) == 200
    assert queue.health()["free_cpu_count"] == 0
    for index in range(200):
        queue.cpu_release(tokens[index % 3], str(index))
    assert queue.health()["free_cpu_count"] == 200


def test_mixed_work_has_exclusive_cpus_and_cancel_releases_cases(queues):
    queue = queues()
    for name in ("erdos", "ahc039"):
        for index in range(200):
            queue.submit(name, str(index), payload(name))
    schedule(queue)
    queue.thread.start()
    with queue.condition:
        erdos_cpus = {cpu for allocation in queue.allocations.values() for cpu in allocation}
        tokens = [token for token, sequence in queue.tokens.items()
                  if queue.metadata[sequence]["problem"] == "ahc039"]
        available = 200 - len(erdos_cpus)
    with ThreadPoolExecutor(max_workers=available) as threads:
        requests = [threads.submit(queue.cpu_lease, tokens[0], str(i), os.getpid()) for i in range(available)]
        assigned = [request.result(timeout=10)["cpu"] for request in requests]
    assert len(set(assigned)) == available
    assert not set(assigned) & erdos_cpus
    assert len(assigned) + len(erdos_cpus) == 200
    queue.cancel("ahc039")
    assert not queue.leases
    assert queue.health()["ahc_running"] == 0
    assert all(record["state"] == "cancelled" for record in queue.states("ahc039", ["0", "199"]).values())


def test_allocation_responds_to_measured_ahc_work(queues):
    queue = queues()
    for name in ("erdos", "ahc039"):
        for index in range(200):
            queue.submit(name, str(index), payload(name))
    schedule(queue)
    before = queue.health()
    ahc = next(sequence for sequence in queue.active if queue.metadata[sequence]["problem"] == "ahc039")
    queue.costs[ahc] = 100
    complete(queue, ahc)
    after = queue.health()
    assert after["estimated_cpu_seconds"]["ahc039"] < before["estimated_cpu_seconds"]["ahc039"]
    assert after["erdos_running"] > before["erdos_running"]
    assert 2 * after["erdos_running"] + after["ahc_cpu_leases"] <= 200


def test_recovery_keeps_results_and_requeues_unfinished_jobs(queues, tmp_path):
    cfg = {"erdos": {**settings()["erdos"], "local_eval_workers": 1}}
    queue = queues(cpus=4, configs=cfg, directory=tmp_path / "durable")
    first = queue.submit("run", "first", payload("erdos", cfg))["sequence"]
    second = queue.submit("run", "second", payload("erdos", cfg))["sequence"]
    schedule(queue)
    complete(queue, first)
    assert queue.result("run", "first")["reward"]["valid"]
    assert second in queue.active
    estimate = queue.estimates["erdos"]
    queue.close()
    restored = queues(cpus=4, configs=cfg, directory=tmp_path / "durable")
    assert restored.estimates["erdos"] == estimate
    assert restored.submit("run", "first", payload("erdos", cfg))["state"] == "done"
    assert restored.submit("run", "second", payload("erdos", cfg))["state"] == "queued"
    schedule(restored)
    assert set(restored.launched) == {second}


def test_retired_ahc_does_not_reserve_cpus_after_service_restart(queues, tmp_path):
    queue = queues(directory=tmp_path / "retired")
    queue.retire_task("ahc039")
    queue.close()
    restored = queues(directory=tmp_path / "retired")
    for index in range(110):
        restored.submit("erdos", str(index), payload("erdos"))
    schedule(restored)
    assert restored.health()["erdos_running"] == 100
    assert restored.health()["ahc_reserved_minimum"] == 0


def test_lease_is_idempotent_and_cannot_be_stolen(queues):
    queue = queues(configs={"ahc039": settings()["ahc039"]}, threaded=True)
    queue.submit("ahc039", "0", payload("ahc039"))
    eventually(lambda: bool(queue.tokens))
    token = next(iter(queue.tokens))
    first = queue.cpu_lease(token, "same", os.getpid())
    assert queue.cpu_lease(token, "same", os.getpid()) == first
    assert len(queue.leases) == 1
    with pytest.raises(ValueError, match="another candidate"):
        queue.cpu_release("wrong-token", "same")
    queue.cpu_release(token, "same")
    queue.cpu_release(token, "same")
    assert queue.health()["free_cpu_count"] == 200


def test_cpu_lease_context_pins_and_releases_on_failure(queues, monkeypatch):
    from evaluation.cpu_lease import evaluation_cpu
    queue = queues(configs={"ahc039": settings()["ahc039"]}, threaded=True)
    queue.submit("ahc039", "0", payload("ahc039"))
    eventually(lambda: bool(queue.tokens))
    current = set(range(200))

    def pin(pid, cpus):
        nonlocal current
        current = set(cpus)

    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(current), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", pin, raising=False)
    with tempfile.TemporaryDirectory(prefix="hd-cpu-", dir="/tmp") as directory:
        endpoint = str(Path(directory) / "broker.sock")
        with SharedServer(endpoint, queue) as server:
            serving = threading.Thread(target=server.serve_forever, daemon=True)
            serving.start()
            monkeypatch.setenv("TTT_CPU_BROKER_SOCKET", endpoint)
            monkeypatch.setenv("TTT_SHARED_JOB_TOKEN", next(iter(queue.tokens)))
            try:
                with pytest.raises(RuntimeError, match="candidate error"):
                    with evaluation_cpu():
                        assert len(current) == 1
                        assert queue.health()["ahc_cpu_leases"] == 1
                        raise RuntimeError("candidate error")
                assert current == set(range(200))
                assert queue.health()["ahc_cpu_leases"] == 0
            finally:
                server.shutdown()
                serving.join(5)


def test_real_shared_client_delivers_reward_and_deduplicates(queues, tmp_path):
    cfg = {"erdos": {**settings()["erdos"], "local_eval_workers": 1}}
    queue = queues(cpus=4, configs=cfg, threaded=True)
    with tempfile.TemporaryDirectory(prefix="hd-client-", dir="/tmp") as directory:
        endpoint = str(Path(directory) / "broker.sock")
        with SharedServer(endpoint, queue) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            client = SharedEvaluator(SimpleNamespace(problem="erdos", shared_eval_socket=endpoint,
                                                      **cfg["erdos"]), tmp_path / "run")
            try:
                future = client.submit("candidate", "candidate", ParentContext())
                eventually(lambda: bool(queue.active))
                assert client.submit("candidate", "candidate", ParentContext()) is future
                complete(queue, next(iter(queue.active)))
                assert future.result(timeout=5).valid
                assert len(queue.launched) == 1
                assert client.cpu_count == 4 and client.capacity == 1
            finally:
                client.close()
                server.shutdown()
                thread.join(5)


def test_legacy_pair_queue_remains_fifo_and_preserves_request_identity(monkeypatch, tmp_path):
    launched = {}
    monkeypatch.setattr(shared_service, "stop_job", lambda token, process=None: None)

    def launch(row, cpus):
        launched[row["sequence"]] = (tuple(cpus), Process())
        return launched[row["sequence"]][1]

    queue = SharedQueue(tmp_path / "pairs", [(0, 1)], launch=launch)
    with tempfile.TemporaryDirectory(prefix="hd-pairs-", dir="/tmp") as directory:
        with SharedServer(str(Path(directory) / "broker.sock"), queue) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            cfg = SimpleNamespace(problem="ac2", eval_cpus=2, local_eval_workers=None,
                                  sandbox_timeout_s=10, shared_eval_socket=str(server.server_address))
            client = SharedEvaluator(cfg, tmp_path / "run")
            try:
                assert "local_eval_workers" not in client.config
                first = client.submit("first", "candidate", ParentContext())
                second = client.submit("second", "candidate", ParentContext())
                eventually(lambda: len(launched) == 1)
                sequence = next(iter(launched))
                assert launched[sequence][0] == (0, 1)
                (queue.directory / f"job-{sequence}.result.json").write_text(json.dumps({
                    "reward": asdict(RewardResult(reward=1, valid=True))}))
                launched[sequence][1].returncode = 0
                assert first.result(timeout=5).valid
                eventually(lambda: len(launched) == 2)
                assert not second.done()
            finally:
                client.close()
                server.shutdown()
                thread.join(5)
                queue.close()


def simulated_plan(arguments, *, available_ram_gib=2048):
    return build_plan(parser().parse_args(arguments), allowed_cpus=list(range(256)),
                      core_groups=[[i, i + 128] for i in range(128)], available_ram_gib=available_ram_gib,
                      inventory={i: {"name": "fixture GPU", "total_gib": 180, "free_gib": 180} for i in range(8)},
                      suite_id="test-plan-no-files-created")


@pytest.mark.parametrize("extra_args,headroom,budget", [([], 2, 110), (["--host-reserve-gib", "64"], 64, 79)])
def test_b200_shell_runner_fits_reported_ram(tmp_path, extra_args, headroom, budget):
    # Capture the real wrapper's arguments without starting models or evaluators.
    interpreter = tmp_path / "capture-python"
    interpreter.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    interpreter.chmod(0o755)
    captured = subprocess.run(
        ["sh", str(ROOT / "run-commands" / "erdos-ahc039-b200.sh"), "--dry-run", *extra_args],
        env={**os.environ, "PYTHON": str(interpreter)}, cwd=tmp_path,
        check=True, capture_output=True, text=True).stdout.splitlines()
    assert captured[:2] == ["-m", "runtime.run_b300_suite"]
    plan = simulated_plan(captured[2:], available_ram_gib=1062.5)
    assert plan["memory"]["host_reserve_gib"] == headroom
    assert plan["memory"]["activation_offload_per_run_gib"] == budget
    assert len(plan["evaluator"]["cpu_ids"]) == 200
    assert [job["gpu_ids"] for job in plan["jobs"].values()] == [[6], [7]]
    for job in plan["jobs"].values():
        assert float(job["environment"]["TTT_ACTIVATION_OFFLOAD_BUDGET_GIB"]) == budget
    with pytest.raises(ValueError, match="RAM plan does not fit"):
        simulated_plan([*captured[2:], "--host-reserve-gib", "128"], available_ram_gib=1062.5)


def test_b200_plan_uses_yaml_and_200_evaluation_cpus():
    plan = simulated_plan(["--tasks", "erdos,ahc039", "--cpu-budget", "200", "--model-cores-per-run", "4"])
    assert not Path(plan["directory"]).exists()
    assert len(plan["evaluator"]["cpu_ids"]) == 200
    assert plan["jobs"]["erdos"]["gpu_ids"] == [6]
    assert plan["jobs"]["ahc039"]["gpu_ids"] == [7]
    models = [set(job["cpu_ids"]) for job in plan["jobs"].values()]
    assert not models[0] & models[1]
    assert not (models[0] | models[1]) & set(plan["evaluator"]["cpu_ids"])
    for name, job in plan["jobs"].items():
        cfg = yaml.safe_load(Path(job["config"]).read_text())
        assert job["budget_s"] == cfg["budget_s"]
        assert job["sandbox_timeout_s"] == cfg["sandbox_timeout_s"]
        assert "--hardware-profile" not in job["command"]
        assert "--coder-model-name" not in job["command"]
        assert "--eval-cpus" not in job["command"]
        assert "--local-eval-workers" not in job["command"]
    assert plan["jobs"]["erdos"]["environment"]["TMPDIR"] != plan["jobs"]["ahc039"]["environment"]["TMPDIR"]
    assert plan["evaluator"]["workers"] == 103
    with pytest.raises(ValueError, match="cannot be combined"):
        simulated_plan(["--tasks", "erdos,ahc039", "--cpu-budget", "200", "--workers", "200"])


def test_b300_pair_mode_still_uses_56_workers_and_112_cpus():
    plan = simulated_plan(["--tasks", "ac1,ac2", "--workers", "56"])
    assert plan["evaluator"]["mode"] == "pairs"
    assert len(plan["evaluator"]["cpu_ids"]) == 112
    assert plan["evaluator"]["workers"] == 56
    assert plan["jobs"]["ac1"]["gpu_ids"] == [0, 1]
    assert plan["jobs"]["ac2"]["gpu_ids"] == [2, 3]


@pytest.mark.parametrize("name", ["erdos", "ahc039"])
def test_shared_configuration_preserves_task_execution_settings(name):
    cfg = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
    merged = dict(cfg)
    args = SimpleNamespace(evaluation_backend="shared", shared_eval_socket="/tmp/fixture.sock")
    configure_evaluation(merged, cfg, {}, args, None)
    for key in ("eval_cpus", "budget_s", "sandbox_timeout_s", "local_eval_workers", "context_short"):
        assert merged[key] == cfg[key]
    assert merged["evaluation_backend"] == "shared"
    assert merged["evaluation"] == {"local": False, "nibi": [], "vulcan": []}


def test_actual_erdos_reward_path_is_identical(monkeypatch):
    from problems.registry import get_problem
    cfg = {"problem": "erdos", "eval_cpus": 2, "budget_s": 1, "sandbox_timeout_s": 10,
           "target": 0.3808, "context_short": True}
    text = "```python\ndef run():\n    return [0.5] * 8, 0.5, 8\n```"
    parent = ParentContext()
    for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "OMP_NUM_THREADS",
                "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        monkeypatch.setenv(key, os.environ.get(key, ""))
    expected = get_problem("erdos", cfg).compute_reward(text, parent, 10)
    actual = execute_payload({"config": cfg, "text": text, "parent": asdict(parent)}, [0, 1], enforce_affinity=False)
    assert expected.valid
    assert actual == asdict(expected)


def test_ahc_connection_preserves_case_budget_and_candidate_identity():
    with tempfile.TemporaryDirectory(prefix="hd-ahc-", dir="/tmp") as directory:
        endpoint = str(Path(directory) / "worker.sock")
        observed = []
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(endpoint)
            server.listen()

            def serve():
                connection, _ = server.accept()
                with connection:
                    observed.append(shared_service.receive(connection))
                    shared_service.send(connection, {"result": {"case_results": [{"absolute_score": 5}] * 150}})

            thread = threading.Thread(target=serve)
            thread.start()
            client = AHCConnection(endpoint, budget_s=10, eval_cpus=1, job_token="candidate-token")
            assert len(client.evaluate("ahc039", "int main(){}", 530)["case_results"]) == 150
            thread.join(5)
        assert observed == [{"problem": "ahc039", "code": "int main(){}", "budget_s": 10,
                             "eval_cpus": 1, "timeout_s": 530, "shared_job_token": "candidate-token"}]


def test_shared_ahc_executes_same_150_cases_with_cpu_admission(monkeypatch, tmp_path):
    import ray
    monkeypatch.setattr(ray, "init", lambda **kwargs: None)
    monkeypatch.setattr(ray, "shutdown", lambda: None)
    from evaluation import ahc_shared
    from evaluation.ahc_worker import evaluate_file
    from examples.ahc.lib import eval_task
    from examples.ahc.lib.result import CaseResult, JudgeResult
    from examples.ahc.lib.tool_wrappers import case_runner

    state = threading.local()
    reservations, compiled, cases, leases = [], [], [], []

    @contextmanager
    def admit_cpu():
        assert not getattr(state, "admitted", False)
        state.admitted = True
        leases.append(threading.get_ident())
        try:
            yield
        finally:
            state.admitted = False

    class ImmediateTask:
        def __init__(self, function):
            self.function = function

        def options(self, **kwargs):
            return self

        def remote(self, *args, **kwargs):
            return self.function(*args, **kwargs)

    def remote(**kwargs):
        reservations.append(kwargs["num_cpus"])
        return ImmediateTask

    def compile_program(*args, **kwargs):
        assert state.admitted
        compiled.append(args)

    def run_case(*args, **kwargs):
        assert state.admitted
        cases.append((args[4], args[5], args[8]))
        return CaseResult(judge_result=JudgeResult.ACCEPTED, message="", absolute_score=100,
                          execution_time=0.01, memory_usage=1024)

    monkeypatch.setattr(ray, "remote", remote)
    monkeypatch.setattr(ray, "get", lambda result: result)
    monkeypatch.setattr(ahc_shared, "evaluation_cpu", admit_cpu)
    monkeypatch.setattr(eval_task, "_exec_fn", None)
    monkeypatch.setattr(eval_task, "load_cached_public_inputs", lambda **kwargs: ["input"] * 150)
    cache = tmp_path / "cache"
    (cache / "tester_binaries").mkdir(parents=True)
    (cache / "tester_binaries" / "ahc039_tester").touch()
    for key, value in {"ALE_BENCH_CACHE": str(cache), "TTT_AHC_JOB_TOKEN": "test-job",
                       "TTT_AHC_OWNER": "test-owner", "TTT_CPU_BROKER_SOCKET": "fixture",
                       "TTT_SHARED_JOB_TOKEN": "test-job"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(case_runner, "run_compile_container", compile_program)
    monkeypatch.setattr(case_runner, "run_single_case_remote", run_case)
    monkeypatch.setattr(case_runner, "time", SimpleNamespace(perf_counter=time.perf_counter, sleep=lambda _: None))
    request, result = tmp_path / "request.json", tmp_path / "result.json"
    request.write_text(json.dumps({"problem": "ahc039", "code": "int main(){}", "budget_s": 10, "eval_cpus": 1}))
    evaluate_file(request, result, "mocked-no-ray-server")
    assert reservations == [0, 1]
    assert len(compiled) == 1 and len(leases) == 151
    assert sorted(cases) == [("ahc039", 10, i) for i in range(150)]
    output = json.loads(result.read_text())
    assert len(output["case_results"]) == 150
    assert all(case["judge_result"] == "ACCEPTED" for case in output["case_results"])
    assert case_runner.run_compile_container is compile_program
    assert case_runner.run_single_case_remote is run_case
