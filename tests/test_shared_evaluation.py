"""Shared CPU admission, durable results, and unchanged scientific evaluators."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace

import pytest

from evaluation import shared_service as service
from evaluation.shared_client import SharedEvaluator, SharedStepPool, reset_shared_attempt, service_status
from problems.base import ParentContext, RewardResult


def payload(problem="ac2", timeout=2):
    entrypoint = "construct_function" if problem == "ac2" else "propose_candidate"
    return {"config": {"problem": problem, "problem_type": problem, "eval_cpus": 2,
                       "sandbox_timeout_s": timeout, "budget_s": 1, "fail_score": 0.0},
            "text": f"```python\ndef {entrypoint}():\n    return [1.0, 1.0]\n```",
            "parent": asdict(ParentContext()), "final_answer": None}


@pytest.fixture(autouse=True)
def restore_execution_environment(monkeypatch):
    for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                 "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        monkeypatch.setenv(name, os.environ.get(name, ""))


def eventually(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("condition did not become true")
        time.sleep(0.01)


class FakeProcess:
    pid = 999999999

    def __init__(self):
        self.returncode = None

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.returncode = self.returncode if self.returncode is not None else -9
        return self.returncode


@pytest.fixture
def controlled_queue(tmp_path, monkeypatch):
    launched = []

    def launch(row, pair):
        process = FakeProcess()
        launched.append((dict(row), pair, process))
        return process

    monkeypatch.setattr(service, "stop_job", lambda token, process=None: process.wait() if process else None)
    queue = service.SharedQueue(tmp_path / "queue", [(2, 3), (4, 5)], launch=launch)
    yield queue, launched
    queue.close()


def finish(queue, launched, index, reward=0.7):
    row, _pair, process = launched[index]
    service.atomic_json(queue.directory / f"job-{row['sequence']}.result.json",
                        {"reward": asdict(RewardResult(reward=reward, valid=True))})
    process.returncode = 0


def test_pairs_require_exact_unique_capacity():
    assert service.cpu_pairs(range(150), 75, allowed=range(160))[-1] == (148, 149)
    for ids, workers in [([0, 1], 2), ([0, 1, 1, 2], 2), ([0, 1, 2], 1)]:
        with pytest.raises(ValueError):
            service.cpu_pairs(ids, workers)
    with pytest.raises(ValueError, match="outside"):
        service.cpu_pairs([0, 1], 1, allowed=[0])


def test_global_fifo_and_capacity_across_runs(controlled_queue):
    queue, launched = controlled_queue
    for namespace, identity in [("ac1", "one"), ("ac2", "two"), ("hadamard", "three"), ("ac1", "four")]:
        queue.submit(namespace, identity, payload())
    eventually(lambda: len(launched) == 2)
    assert [row["identity"] for row, _, _ in launched] == ["one", "two"]
    assert queue.health()["running"] == 2
    assert queue.health()["queued"] == 2
    assert set(launched[0][1]).isdisjoint(launched[1][1])
    finish(queue, launched, 1)
    eventually(lambda: len(launched) == 3)
    assert launched[2][0]["identity"] == "three"
    finish(queue, launched, 0)
    eventually(lambda: len(launched) == 4)
    assert launched[3][0]["identity"] == "four"
    assert queue.health()["running"] == 2


def test_request_deduplication_rejects_changed_inputs(controlled_queue):
    queue, launched = controlled_queue
    first = queue.submit("run", "candidate", payload())
    assert queue.submit("run", "candidate", payload())["sequence"] == first["sequence"]
    with pytest.raises(ValueError, match="different inputs"):
        queue.submit("run", "candidate", payload(timeout=3))
    eventually(lambda: len(launched) == 1)
    finish(queue, launched, 0)
    eventually(lambda: queue.states("run", ["candidate"])["candidate"]["state"] == "done")
    assert queue.result("run", "candidate")["reward"]["reward"] == 0.7
    assert queue.db.execute("SELECT payload FROM jobs").fetchone()[0] == ""
    assert not list(queue.directory.glob("job-*.request.json"))


def test_cancel_affects_only_one_run(controlled_queue):
    queue, launched = controlled_queue
    queue.submit("run-a", "one", payload())
    queue.submit("run-b", "one", payload())
    queue.submit("run-a", "two", payload())
    eventually(lambda: len(launched) == 2)
    queue.cancel("run-a")
    assert queue.states("run-a", ["one", "two"])["one"]["state"] == "cancelled"
    assert queue.states("run-a", ["one", "two"])["two"]["state"] == "cancelled"
    assert queue.states("run-b", ["one"])["one"]["state"] == "running"
    with pytest.raises(RuntimeError, match="retired"):
        queue.submit("run-a", "late-arrival", payload())


def test_ac2_scoring_has_no_new_wall_clock_limit(controlled_queue):
    queue, launched = controlled_queue
    queue.submit("run", "one", payload("ac2", timeout=0.01))
    eventually(lambda: len(launched) == 1)
    with queue.condition:
        assert queue.active[0][2] == float("inf")


def test_worker_failure_frees_only_its_slot(controlled_queue):
    queue, launched = controlled_queue
    for identity in ("one", "two", "three"):
        queue.submit("run", identity, payload())
    eventually(lambda: len(launched) == 2)
    launched[0][2].returncode = -9
    eventually(lambda: len(launched) == 3)
    assert queue.states("run", ["one"])["one"]["state"] == "failed"
    assert "without a result" in queue.result("run", "one")["error"]
    assert queue.states("run", ["two"])["two"]["state"] == "running"


def test_completed_worker_file_recovered_after_broker_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "stop_job", lambda *args: None)
    queue = service.SharedQueue(tmp_path, [(0, 1)], launch=lambda row, pair: FakeProcess())
    queue.submit("run", "one", payload())
    eventually(lambda: queue.health()["running"] == 1)
    with queue.condition:
        queue.stopping = True
        queue.condition.notify_all()
    queue.thread.join()
    service.atomic_json(tmp_path / "job-1.result.json", {"reward": asdict(RewardResult(reward=0.9))})
    queue.db.close()
    queue.lock_file.close()  # Simulate broker death after the worker wrote its result.
    launches = []
    recovered = service.SharedQueue(tmp_path, [(0, 1)], launch=lambda *args: launches.append(args))
    try:
        assert recovered.states("run", ["one"])["one"]["state"] == "done"
        assert recovered.result("run", "one")["reward"]["reward"] == 0.9
        assert launches == []
    finally:
        recovered.close()


def test_client_reconnect_uses_result_and_ignores_volatile_config(controlled_queue):
    queue, launched = controlled_queue
    with tempfile.TemporaryDirectory(prefix="shared-eval-") as temporary:
        socket_path = Path(temporary) / "service.sock"
        server = service.SharedServer(socket_path, queue)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        run = Path(temporary) / "run"
        cfg = SimpleNamespace(**payload()["config"], shared_eval_socket=str(socket_path), _resume_dir=None)
        try:
            assert service_status(socket_path)["workers"] == 2
            client = SharedEvaluator(cfg, run)
            future = client.submit("one", payload()["text"], ParentContext())
            eventually(lambda: len(launched) == 1)
            finish(queue, launched, 0)
            assert future.result(timeout=5).reward == 0.7
            with pytest.raises(RuntimeError, match="Another controller"):
                reset_shared_attempt(run, socket_path)
            client.close()
            cfg._resume_dir = "/changed-on-resume"
            cfg.vllm_gpu_memory_utilization = 0.5
            again = SharedEvaluator(cfg, run)
            try:
                assert again.submit("one", payload()["text"], ParentContext()).result(timeout=5).reward == 0.7
                assert len(launched) == 1
            finally:
                again.close()
            old_namespace = json.loads((run / "shared_eval/identity.json").read_text())["namespace"]
            assert reset_shared_attempt(run, socket_path) != old_namespace
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


@pytest.mark.parametrize("problem", ["ac1", "ac2"])
def test_full_scientific_path_matches_local(problem, monkeypatch):
    request = payload(problem)
    from problems.registry import get_problem
    expected = get_problem(problem, request["config"]).compute_reward(
        request["text"], ParentContext(), 2)
    actual = service.execute_payload(request, (0, 1), enforce_affinity=False)
    assert actual["valid"] and expected.valid
    assert actual["raw_score"] == pytest.approx(expected.raw_score)
    assert actual["reward"] == pytest.approx(expected.reward)
    assert actual["construction"] == expected.construction


def test_actual_timeout_preserved_and_queue_time_not_subtracted(monkeypatch):
    seen = []
    from problems import registry

    class Problem:
        def compute_reward(self, text, parent, timeout, **options):
            seen.append(timeout)
            return RewardResult()

    monkeypatch.setattr(registry, "get_problem", lambda name, cfg: Problem())
    for name, timeout in [("ac1", 1100), ("ac2", 1500), ("hadamard", 500)]:
        service.execute_payload(payload(name, timeout), (2, 3), enforce_affinity=False)
    assert seen == [1100, 1500, 500]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert os.environ["OMP_NUM_THREADS"] == "2"


def test_step_shutdown_waits_for_result_callbacks():
    from concurrent.futures import Future
    client = object.__new__(SharedEvaluator)
    client.condition = threading.Condition(threading.RLock())
    client.completing = set()
    future = Future()
    client.pending = {"one": future}
    client.states = {}
    callback_started = threading.Event()
    callback_finish = threading.Event()
    future.add_done_callback(lambda _: (callback_started.set(), callback_finish.wait(3)))
    thread = threading.Thread(target=lambda: client._complete(future, result=RewardResult()))
    thread.start()
    assert callback_started.wait(2)
    pool = SharedStepPool(client)
    pool.futures = [future]
    stopped = threading.Event()
    shutdown = threading.Thread(target=lambda: (pool.shutdown(), stopped.set()))
    shutdown.start()
    assert not stopped.wait(0.05)
    callback_finish.set()
    assert stopped.wait(2)
    thread.join()
    shutdown.join()


def test_failed_poller_rejects_subsequent_submissions():
    client = object.__new__(SharedEvaluator)
    client.condition = threading.Condition(threading.RLock())
    client.completing = set()
    client.pending = {}
    client.config = {}
    client.closed = False
    client._fail(RuntimeError("service failed"))
    with pytest.raises(RuntimeError, match="service failed"):
        client.submit("later", "text", ParentContext())


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="Linux affinity integration")
def test_real_worker_affinity_gpu_hiding_and_full_scoring(tmp_path):
    ids = sorted(os.sched_getaffinity(0))[:2]
    if len(ids) < 2:
        pytest.skip("requires two allowed logical CPUs")
    queue = service.SharedQueue(tmp_path, [tuple(ids)])
    request = payload(timeout=10)
    request["text"] = ("```python\nimport os\ndef construct_function():\n"
                       "    print('CPU_PAIR=' + repr(sorted(os.sched_getaffinity(0))))\n"
                       "    print('CUDA=' + repr(os.environ.get('CUDA_VISIBLE_DEVICES')))\n"
                       "    return [1.0, 1.0]\n```")
    try:
        queue.submit("integration", "one", request)
        eventually(lambda: queue.states("integration", ["one"])["one"]["state"] == "done", timeout=30)
        result = queue.result("integration", "one")["reward"]
        assert result["valid"], result["msg"]
        assert f"CPU_PAIR={ids}" in result["stdout"]
        assert "CUDA=''" in result["stdout"]
    finally:
        queue.close()
