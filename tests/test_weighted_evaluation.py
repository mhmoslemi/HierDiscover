"""Shared CPU ownership, admission, recovery and launch/evaluator compatibility."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import runpy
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
from evaluation.shared_client import SharedEvaluator, rpc
from evaluation.shared_service import SharedQueue, SharedServer, execute_payload, stop_job
from evaluation.weighted_queue import WeightedQueue
from problems.base import ParentContext, RewardResult
from runtime.evaluation_config import configure_evaluation
from runtime.run_b300_suite import ROOT, build_plan, parser


def settings(ahc_problem="ahc039"):
    return {"erdos": {"eval_cpus": 2, "budget_s": 1100, "sandbox_timeout_s": 1200,
                      "local_eval_workers": 110},
            ahc_problem: {"eval_cpus": 1, "budget_s": 10 if ahc_problem == "ahc039" else 2,
                          "sandbox_timeout_s": 530, "local_eval_workers": 139,
                          "eval_python": sys.executable}}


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


def test_cleanup_matches_live_owner_and_ignores_zombies(tmp_path):
    from evaluation.ahc_processes import owned_processes

    for pid, token, state in ((910001, "candidate", "D"), (910002, "candidate", "Z"),
                              (910003, "other-candidate", "S"), (910004, "candidate-extra", "R")):
        process = tmp_path / str(pid)
        process.mkdir()
        (process / "environ").write_bytes(f"TTT_SHARED_JOB_TOKEN={token}\0".encode())
        (process / "stat").write_text(f"{pid} (worker (case)) {state} 1 1 1")
    assert owned_processes("TTT_SHARED_JOB_TOKEN", "candidate", proc_root=tmp_path) == {
        910001: "worker (case), state=D"}


def test_cleanup_skips_disappearing_process_and_still_finds_live_owner(tmp_path, monkeypatch):
    from evaluation.ahc_processes import owned_processes

    for pid in (486904, 910001):
        directory = tmp_path / str(pid)
        directory.mkdir()
        (directory / "environ").write_bytes(b"TTT_AHC_JOB_TOKEN=candidate\0")
        (directory / "stat").write_text(f"{pid} (case worker) S 1 1 1")
    (tmp_path / "self").mkdir()
    vanished = tmp_path / "486904" / "environ"
    original_stat, original_read = Path.stat, Path.read_bytes

    def stat(path, *args, **kwargs):
        if path == vanished:
            raise ProcessLookupError(3, "No such process", str(path))
        return original_stat(path, *args, **kwargs)

    def read(path):
        if path == vanished:
            raise ProcessLookupError(3, "No such process", str(path))
        return original_read(path)

    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(Path, "read_bytes", read)
    assert owned_processes("TTT_AHC_JOB_TOKEN", "candidate", proc_root=tmp_path) == {
        910001: "case worker, state=S"}


def test_completed_ahc_keeps_cpu_until_delayed_descendant_exits(queues, monkeypatch):
    from evaluation import ahc_processes

    cfg = {"ahc039": {**settings()["ahc039"], "local_eval_workers": 1}}
    queue = queues(cpus=12, configs=cfg)
    first = queue.submit("ahc", "first", payload("ahc039", cfg))["sequence"]
    second = queue.submit("ahc", "second", payload("ahc039", cfg))["sequence"]
    schedule(queue)
    token = queue.launched[first][0]["token"]
    queue.leases["unfinished-case"] = {"sequence": first, "token": token, "pid": 910001,
                                       "cpu": 0, "started": time.monotonic()}
    elapsed = [0.0]
    signals = []

    def pause(duration):
        assert first in queue.active and second not in queue.launched
        assert 0 not in queue._free_cpus()
        elapsed[0] += duration

    monkeypatch.setattr(ahc_processes, "time", SimpleNamespace(monotonic=lambda: elapsed[0], sleep=pause))
    monkeypatch.setattr(ahc_processes, "owned_processes", lambda *args: (
        {910001: "sync, state=D"} if elapsed[0] < 0.35 else {}))
    monkeypatch.setattr(ahc_processes.os, "kill", lambda pid, sig: signals.append(pid))
    monkeypatch.setattr(shared_service, "stop_job", stop_job)
    complete(queue, first)
    assert elapsed[0] >= 0.35 and set(signals) == {910001}
    assert queue.result("ahc", "first")["reward"]["valid"]
    assert second in queue.launched and queue.failure is None
    assert not queue.leases and len(queue._free_cpus()) == 12
    queue.launched[second][2].returncode = 0


def test_cleanup_reports_uninterruptible_process_without_releasing_it(monkeypatch):
    from evaluation import ahc_processes

    elapsed = [0.0]
    monkeypatch.setattr(ahc_processes, "time", SimpleNamespace(
        monotonic=lambda: elapsed[0], sleep=lambda seconds: elapsed.__setitem__(0, elapsed[0] + seconds)))
    monkeypatch.setattr(ahc_processes, "owned_processes", lambda *args: {910001: "sync, state=D"})
    monkeypatch.setattr(ahc_processes.os, "kill", lambda *args: None)
    with pytest.raises(RuntimeError, match=r"CPU ownership retained: 910001 \(sync, state=D\)"):
        ahc_processes.stop_owned_processes("TTT_SHARED_JOB_TOKEN", "candidate", timeout_s=0.2)
    assert elapsed[0] == pytest.approx(0.2)


def test_cleanup_reaps_real_child_without_stopping_peer():
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) as peer:
        with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) as child:
            try:
                stop_job("isolated-cleanup-test", child)
                assert child.poll() is not None
                assert peer.poll() is None
            finally:
                peer.terminate()
                if child.poll() is None:
                    child.kill()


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


@pytest.mark.parametrize("name,floor", [("ahc039", 8), ("ahc058", 2)])
def test_ahc_headroom_is_available_until_task_retires(queues, name, floor):
    cfg = settings(name)
    queue = queues(configs=cfg)
    for index in range(110):
        queue.submit("erdos", str(index), payload("erdos", cfg))
    schedule(queue)
    assert queue.health()["erdos_running"] == (200 - floor) // 2
    assert queue.health()["free_cpu_count"] == floor
    queue.submit(name, "0", payload(name, cfg))
    schedule(queue)
    assert queue.health()["ahc_running"] == 1
    queue.cancel(name)
    queue.retire_task(name)
    schedule(queue)
    assert queue.health()["erdos_running"] == 100
    assert queue.health()["free_cpu_count"] == 0


@pytest.mark.parametrize("name", ["ahc039", "ahc058"])
def test_case_concurrency_is_separate_from_candidate_cap_and_watchdog(queues, name):
    cfg = {name: settings(name)[name]}
    queue = queues(configs=cfg)
    for index in range(139):
        queue.submit(name, str(index), payload(name, cfg))
    schedule(queue)
    assert queue.health()["ahc_running"] == 3
    assert queue.health()["queued"] == 136
    waiting = queue.states(name, ["138"])["138"]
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


@pytest.mark.parametrize("ahc_problem", ["ahc039", "ahc058"])
def test_mixed_work_has_exclusive_cpus_and_cancel_releases_cases(queues, ahc_problem):
    cfg = settings(ahc_problem)
    queue = queues(configs=cfg)
    for name in ("erdos", ahc_problem):
        for index in range(200):
            queue.submit(name, str(index), payload(name, cfg))
    schedule(queue)
    queue.thread.start()
    with queue.condition:
        erdos_cpus = {cpu for allocation in queue.allocations.values() for cpu in allocation}
        tokens = [token for token, sequence in queue.tokens.items()
                  if queue.metadata[sequence]["problem"] == ahc_problem]
        available = 200 - len(erdos_cpus)
    with ThreadPoolExecutor(max_workers=available) as threads:
        requests = [threads.submit(queue.cpu_lease, tokens[0], str(i), os.getpid()) for i in range(available)]
        assigned = [request.result(timeout=10)["cpu"] for request in requests]
    assert len(set(assigned)) == available
    assert not set(assigned) & erdos_cpus
    assert len(assigned) + len(erdos_cpus) == 200
    queue.cancel(ahc_problem)
    assert not queue.leases
    assert queue.health()["ahc_running"] == 0
    assert all(record["state"] == "cancelled" for record in queue.states(ahc_problem, ["0", "199"]).values())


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


@pytest.mark.parametrize("name", ["ahc039", "ahc058"])
def test_ahc_client_keeps_pending_work_and_retries_during_broker_failure(queues, monkeypatch, tmp_path, name):
    cfg = {name: {**settings(name)[name], "local_eval_workers": 1}}
    queue = queues(cpus=12, configs=cfg)
    queue.ahc_evaluator = SimpleNamespace(identity={"benchmark": {}, "tools": {}, "dependencies": {}})
    health_failed, submit_failed = threading.Event(), threading.Event()
    original_health, original_submit = queue.health, queue.submit

    def health():
        value = original_health()
        if value["failure"]:
            health_failed.set()
        return value

    def submit(*args):
        if queue.failure:
            submit_failed.set()
        return original_submit(*args)

    monkeypatch.setattr(queue, "health", health)
    monkeypatch.setattr(queue, "submit", submit)
    # Like `python -m`, load the entrypoint separately from WeightedQueue's
    # import of shared_service; retry classification must survive both copies.
    entrypoint = runpy.run_path(str(ROOT / "evaluation" / "shared_service.py"))
    with tempfile.TemporaryDirectory(prefix="hd-recovery-", dir="/tmp") as directory:
        with entrypoint["SharedServer"](str(Path(directory) / "broker.sock"), queue) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            client = SharedEvaluator(SimpleNamespace(problem=name, **cfg[name],
                                     shared_eval_socket=str(server.server_address)), tmp_path / "run")
            try:
                first = client.submit("first", "candidate", ParentContext())
                queue.failure = "Weighted evaluator dispatch failed: delayed process cleanup"
                with ThreadPoolExecutor(max_workers=1) as executor:
                    submission = executor.submit(client.submit, "second", "candidate", ParentContext())
                    try:
                        assert health_failed.wait(5) and submit_failed.wait(5)
                        assert not first.done() and not submission.done()
                        assert client.error is None
                    finally:
                        # Recovery exposes the same queue and evaluator identity.
                        queue.failure = None
                    second = submission.result(timeout=5)
                schedule(queue)
                complete(queue, min(queue.active))
                complete(queue, min(queue.active))
                assert first.result(timeout=5).valid and second.result(timeout=5).valid
                assert client.error is None
                assert queue.db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 2
                # Invalid requests are still fatal; they must never be retried.
                with pytest.raises(RuntimeError, match="different inputs"):
                    rpc(server.server_address, {"action": "submit", "namespace": client.namespace,
                        "identity": "first", "payload": {**payload(name, cfg), "text": "changed"}})
            finally:
                client.close()
                server.shutdown()
                thread.join(5)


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
@pytest.mark.parametrize("name", ["ahc039", "ahc058"])
def test_b200_shell_runner_fits_reported_ram(tmp_path, extra_args, headroom, budget, name):
    # Capture the real wrapper's arguments without starting models or evaluators.
    interpreter = tmp_path / "capture-python"
    interpreter.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    interpreter.chmod(0o755)
    captured = subprocess.run(
        ["sh", str(ROOT / "run-commands" / f"erdos-{name}-b200.sh"), "--dry-run", *extra_args],
        env={**os.environ, "PYTHON": str(interpreter)}, cwd=tmp_path,
        check=True, capture_output=True, text=True).stdout.splitlines()
    assert captured[:2] == ["-m", "runtime.run_b300_suite"]
    plan = simulated_plan(captured[2:], available_ram_gib=1062.5)
    assert plan["memory"]["host_reserve_gib"] == headroom
    assert plan["memory"]["activation_offload_per_run_gib"] == budget
    assert len(plan["evaluator"]["cpu_ids"]) == 200
    assert set(plan["jobs"]) == {"erdos", name}
    assert [job["gpu_ids"] for job in plan["jobs"].values()] == [[6], [7]]
    for job in plan["jobs"].values():
        assert float(job["environment"]["TTT_ACTIVATION_OFFLOAD_BUDGET_GIB"]) == budget
    with pytest.raises(ValueError, match="RAM plan does not fit"):
        simulated_plan([*captured[2:], "--host-reserve-gib", "128"], available_ram_gib=1062.5)


@pytest.mark.parametrize("ahc_problem", ["ahc039", "ahc058"])
def test_b200_plan_uses_yaml_and_200_evaluation_cpus(ahc_problem):
    plan = simulated_plan(["--tasks", f"erdos,{ahc_problem}", "--cpu-budget", "200", "--model-cores-per-run", "4"])
    assert not Path(plan["directory"]).exists()
    assert len(plan["evaluator"]["cpu_ids"]) == 200
    assert plan["jobs"]["erdos"]["gpu_ids"] == [6]
    assert plan["jobs"][ahc_problem]["gpu_ids"] == [7]
    models = [set(job["cpu_ids"]) for job in plan["jobs"].values()]
    assert not models[0] & models[1]
    assert not (models[0] | models[1]) & set(plan["evaluator"]["cpu_ids"])
    for name, job in plan["jobs"].items():
        cfg = yaml.safe_load(Path(job["config"]).read_text())
        assert job["budget_s"] == cfg["budget_s"]
        assert job["sandbox_timeout_s"] == cfg["sandbox_timeout_s"]
        for key in ("budget_s", "sandbox_timeout_s", "local_eval_workers"):
            assert plan["evaluator"]["task_configs"][name][key] == cfg[key]
        # The AHC YAML's two CPUs are for standalone and whole-core runs; this
        # suite leases one CPU per case and says so on the command line.
        assert plan["evaluator"]["task_configs"][name]["eval_cpus"] == (2 if name == "erdos" else 1)
        assert ("--eval-cpus" in job["command"]) == (name != "erdos")
        if name != "erdos":
            assert cfg["eval_cpus"] == 2
            assert job["command"][job["command"].index("--eval-cpus") + 1] == "1"
        assert "--hardware-profile" not in job["command"]
        assert "--coder-model-name" not in job["command"]
        assert "--local-eval-workers" not in job["command"]
    assert plan["jobs"]["erdos"]["environment"]["TMPDIR"] != plan["jobs"][ahc_problem]["environment"]["TMPDIR"]
    assert plan["evaluator"]["workers"] == 103
    with pytest.raises(ValueError, match="cannot be combined"):
        simulated_plan(["--tasks", f"erdos,{ahc_problem}", "--cpu-budget", "200", "--workers", "200"])


def test_b200_ahc058_resume_and_problem_validation(tmp_path):
    erdos_run, ahc_run = tmp_path / "erdos", tmp_path / "ahc"
    for directory, name in ((erdos_run, "erdos"), (ahc_run, "ahc058")):
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps({"problem": name}))
    arguments = ["--tasks", "erdos,ahc058", "--cpu-budget", "200", "--erdos-resume", str(erdos_run)]
    plan = simulated_plan(arguments)
    assert plan["jobs"]["erdos"]["command"][-2:] == ["--resume", str(erdos_run)]
    assert "--resume" not in plan["jobs"]["ahc058"]["command"]
    plan = simulated_plan([*arguments, "--ahc058-resume", str(ahc_run)])
    assert plan["jobs"]["ahc058"]["command"][-2:] == ["--resume", str(ahc_run)]
    (ahc_run / "config.json").write_text(json.dumps({"problem": "ahc039"}))
    with pytest.raises(ValueError, match="resume directory belongs to 'ahc039'"):
        simulated_plan([*arguments, "--ahc058-resume", str(ahc_run)])
    with pytest.raises(ValueError, match="one AHC problem"):
        simulated_plan(["--tasks", "erdos,ahc039,ahc058", "--cpu-budget", "200"])


@pytest.mark.parametrize("available_ram_gib", [790.2, 1062.5])
def test_named_b200_resume_wrapper_keeps_resources(tmp_path, available_ram_gib):
    interpreter = tmp_path / "capture-python"
    interpreter.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    interpreter.chmod(0o755)
    captured = subprocess.run(
        ["sh", str(ROOT / "run-commands/resume-erdos-ahc058-b200.sh"), "--dry-run"],
        env={**os.environ, "PYTHON": str(interpreter)}, cwd=tmp_path,
        check=True, capture_output=True, text=True).stdout.splitlines()
    args = parser().parse_args(captured[2:])
    assert args.erdos_resume == "runs/erdos-hinge-1217-0849-triout104"
    assert args.ahc058_resume == "runs/ahc058-hinge-1217-0849-triout106"
    assert args.cpu_budget == 200 and args.erdos_gpus == "6" and args.ahc058_gpus == "7"
    assert args.ram_plan_mode == "runtime" and args.offload_budget_gib == 64
    assert args.dry_run
    resumes = []
    for name in ("erdos", "ahc058"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps({"problem": name}))
        resumes.extend([f"--{name}-resume", str(directory)])
    arguments = [*captured[2:], *resumes]
    plan = simulated_plan(arguments, available_ram_gib=available_ram_gib)
    memory = plan["memory"]
    assert memory["mode"] == "runtime"
    assert memory["activation_offload_per_run_gib"] == 64
    assert memory["estimates_fit"] == (available_ram_gib >= 970)
    assert memory["estimated_shortfall_gib"] == pytest.approx(max(0, 970 - available_ram_gib))
    assert len(plan["evaluator"]["cpu_ids"]) == 200
    assert plan["jobs"]["erdos"]["gpu_ids"] == [6]
    assert plan["jobs"]["ahc058"]["gpu_ids"] == [7]
    for name, job in plan["jobs"].items():
        assert job["command"][-2:] == ["--resume", str(tmp_path / name)]
        assert float(job["environment"]["TTT_ACTIVATION_OFFLOAD_BUDGET_GIB"]) == 64
    if available_ram_gib < 970:
        with pytest.raises(ValueError, match="RAM plan does not fit"):
            simulated_plan([*arguments, "--ram-plan-mode", "strict"], available_ram_gib=available_ram_gib)
    with pytest.raises(ValueError, match="offload caps"):
        simulated_plan(arguments, available_ram_gib=129)
    inventory = {gpu: dict(info) for gpu, info in plan["gpu_inventory"].items()}
    inventory[7]["free_gib"] = 10
    with pytest.raises(ValueError, match="GPUs already have"):
        build_plan(parser().parse_args(arguments), allowed_cpus=list(range(256)),
                   core_groups=[[i, i + 128] for i in range(128)], available_ram_gib=available_ram_gib,
                   inventory=inventory, suite_id="test-plan-no-files-created")


def test_runtime_ram_planning_requires_resume_and_an_explicit_cap(tmp_path):
    arguments = ["--tasks", "erdos,ahc058", "--cpu-budget", "200", "--ram-plan-mode", "runtime"]
    with pytest.raises(ValueError, match="every selected task"):
        simulated_plan([*arguments, "--offload-budget-gib", "64"])
    for name in ("erdos", "ahc058"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps({"problem": name}))
        arguments.extend([f"--{name}-resume", str(directory)])
    with pytest.raises(ValueError, match="explicit --offload-budget-gib"):
        simulated_plan(arguments, available_ram_gib=790.2)
    with pytest.raises(ValueError, match="at least 64 GiB"):
        simulated_plan([*arguments, "--offload-budget-gib", "32"], available_ram_gib=790.2)


def test_b300_pair_mode_still_uses_56_workers_and_112_cpus():
    plan = simulated_plan(["--tasks", "ac1,ac2", "--workers", "56"])
    assert plan["evaluator"]["mode"] == "pairs"
    assert len(plan["evaluator"]["cpu_ids"]) == 112
    assert plan["evaluator"]["workers"] == 56
    assert plan["jobs"]["ac1"]["gpu_ids"] == [0, 1]
    assert plan["jobs"]["ac2"]["gpu_ids"] == [2, 3]


AHC_PAIR_ARGUMENTS = ["--tasks", "ahc039,ahc058", "--workers", "110", "--model-cores-per-run", "9",
                      "--ahc039-gpus", "0,1,2,3", "--ahc058-gpus", "4,5,6,7"]


def test_ahc_pair_suite_gives_every_worker_one_whole_core():
    plan = simulated_plan(AHC_PAIR_ARGUMENTS)
    evaluator = plan["evaluator"]
    assert evaluator["mode"] == "pairs" and evaluator["workers"] == 110
    assert plan["total_evaluation_workers"] == 110 and evaluator["task_configs"] == {}
    cpus = evaluator["cpu_ids"]
    assert len(cpus) == len(set(cpus)) == 220
    # Consecutive IDs are the two threads of one physical core (n and n + 128 here).
    assert all(cpus[index + 1] == cpus[index] + 128 for index in range(0, 220, 2))
    assert shared_service.cpu_pairs(cpus, 110) == [(core, core + 128) for core in range(18, 128)]
    models = {name: set(job["cpu_ids"]) for name, job in plan["jobs"].items()}
    assert all(len(model) == 18 for model in models.values())
    assert not models["ahc039"] & models["ahc058"]
    assert not (models["ahc039"] | models["ahc058"]) & set(cpus)
    assert len(models["ahc039"] | models["ahc058"] | set(cpus)) == 256
    # The broker itself stays on the model cores, off every timed core.
    assert set(evaluator["service_cpu_ids"]) == models["ahc039"] | models["ahc058"]
    command = evaluator["command"]
    assert command[command.index("--workers") + 1] == "110"
    assert command[command.index("--service-cpu-ids") + 1] == ",".join(map(str, evaluator["service_cpu_ids"]))
    assert "--cpu-budget" not in command and "--task-configs" not in command
    assert plan["jobs"]["ahc039"]["gpu_ids"] == [0, 1, 2, 3]
    assert plan["jobs"]["ahc058"]["gpu_ids"] == [4, 5, 6, 7]
    for name, job in plan["jobs"].items():
        cfg = yaml.safe_load(Path(job["config"]).read_text())
        assert cfg["problem"] == name and cfg["eval_cpus"] == 2
        # Each run keeps its own time limit: 3 s for AHC039 on this host, upstream's 2 s for AHC058.
        assert cfg["budget_s"] == job["budget_s"] == {"ahc039": 3, "ahc058": 2}[name]
        # The whole-candidate watchdog must outlast 150 full-length cases plus compilation.
        assert cfg["sandbox_timeout_s"] > 150 * (cfg["budget_s"] + 0.6) + 60
        assert job["evaluation_backend"] == "shared" and job["evaluation_workers"] == 110
        assert job["environment"]["CUDA_VISIBLE_DEVICES"] == ",".join(map(str, job["gpu_ids"]))
        command = job["command"]
        assert command[command.index("--config") + 1] == str(ROOT / "configs" / f"{name}.yaml")
        assert command[command.index("--shared-eval-socket") + 1] == evaluator["socket"]
        assert command[command.index("--hardware-profile") + 1] == "B300_full_ram"
        assert command[command.index("--coder-model-name") + 1] == "/home/mhm/models/gpt-oss-120b"
        # Rollout counts, learning rate, time limit and CPUs per case all come from the YAML.
        assert "--eval-cpus" not in command and "--local-eval-workers" not in command
    assert (plan["jobs"]["ahc039"]["environment"]["TMPDIR"]
            != plan["jobs"]["ahc058"]["environment"]["TMPDIR"])


def test_ahc_pair_suite_rejects_layouts_it_cannot_isolate(tmp_path):
    with pytest.raises(ValueError, match="whole two-thread cores"):
        simulated_plan([*AHC_PAIR_ARGUMENTS[:3], "111", *AHC_PAIR_ARGUMENTS[4:]])
    with pytest.raises(ValueError, match="GPU assignments overlap"):
        simulated_plan([*AHC_PAIR_ARGUMENTS[:-1], "3,4,5,6"])
    # A mixed suite still needs the weighted CPU budget.
    with pytest.raises(ValueError, match="require --cpu-budget"):
        simulated_plan(["--tasks", "erdos,ahc039", "--workers", "110"])
    single = yaml.safe_load((ROOT / "configs" / "ahc039.yaml").read_text())
    single["eval_cpus"] = 1
    (tmp_path / "ahc039.yaml").write_text(yaml.safe_dump(single))
    with pytest.raises(ValueError, match="eval_cpus=2"):
        simulated_plan([*AHC_PAIR_ARGUMENTS, "--ahc039-config", str(tmp_path / "ahc039.yaml")])
    # One AHC run alone uses the same pool.
    plan = simulated_plan(["--tasks", "ahc039", "--workers", "64", "--ahc039-gpus", "0,1,2,3"])
    assert plan["evaluator"]["workers"] == 64 and len(plan["evaluator"]["cpu_ids"]) == 128


FAST_CORES = [0, 1, 16, 17, 32, 33, 48, 49, 64, 65, 80, 81, 96, 97, 112, 113]


@pytest.mark.parametrize("environment,workers,cores,fast", [
    ({}, 110, 8, FAST_CORES),
    ({"EVAL_WORKERS": "64", "MODEL_CORES_PER_RUN": "12"}, 64, 12, FAST_CORES),
    ({"FAST_CORES": "", "MODEL_CORES_PER_RUN": "9"}, 110, 9, [])])
def test_ahc_pair_shell_runner(tmp_path, environment, workers, cores, fast):
    interpreter = tmp_path / "capture-python"
    interpreter.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    interpreter.chmod(0o755)
    captured = subprocess.run(
        ["sh", str(ROOT / "run-commands" / "ahc039-ahc058-b300.sh"), "--dry-run"],
        env={**os.environ, "PYTHON": str(interpreter), **environment}, cwd=tmp_path,
        check=True, capture_output=True, text=True).stdout.splitlines()
    assert captured[:2] == ["-m", "runtime.run_b300_suite"]
    args = parser().parse_args(captured[2:])
    assert args.tasks == "ahc039,ahc058" and args.dry_run and args.cpu_budget is None
    assert (args.workers, args.model_cores_per_run) == (workers, cores)
    assert (args.ahc039_gpus, args.ahc058_gpus) == ("0,1,2,3", "4,5,6,7")
    assert args.model_core_ids == (",".join(map(str, fast)) or None)
    plan = simulated_plan(captured[2:])
    evaluation = plan["evaluator"]["cpu_ids"]
    assert plan["evaluator"]["workers"] == workers and len(evaluation) == 2 * workers
    # The host's faster cores serve the models; no timed case runs on one.
    models = {cpu for job in plan["jobs"].values() for cpu in job["cpu_ids"]}
    assert set(fast) <= models and not set(fast) & set(evaluation)
    assert not {cpu + 128 for cpu in fast} & set(evaluation)
    assert all(len(job["cpu_ids"]) == 2 * cores for job in plan["jobs"].values())


def test_model_core_ids_must_fit_the_model_reservation():
    from runtime.run_b300_suite import allocate_cpus
    # B300 order: sockets interleaved, so each job's cores share a socket.
    groups = [[core, core + 128] for pair in zip(range(64), range(64, 128)) for core in pair]
    models, evaluation = allocate_cpus(groups, ["ahc039", "ahc058"], 8, 110, whole_cores=True,
                                       model_core_ids=FAST_CORES)
    assert models["ahc039"] == sorted(FAST_CORES[:8] + [core + 128 for core in FAST_CORES[:8]])
    assert models["ahc058"] == sorted(FAST_CORES[8:] + [core + 128 for core in FAST_CORES[8:]])
    assert len(evaluation) == 220 and not set(FAST_CORES) & set(evaluation)
    with pytest.raises(ValueError, match="more cores than the model jobs reserve"):
        allocate_cpus(groups, ["ahc039", "ahc058"], 7, 110, whole_cores=True, model_core_ids=FAST_CORES)
    with pytest.raises(ValueError, match="outside the allowed set"):
        allocate_cpus(groups, ["ahc039", "ahc058"], 8, 110, whole_cores=True, model_core_ids=[999])
    with pytest.raises(ValueError, match="whole two-thread cores"):
        allocate_cpus(groups, ["ahc039", "ahc058"], 8, 113, whole_cores=True, model_core_ids=FAST_CORES)


def ahc_pair_payload(name="ahc039", eval_cpus=2):
    return {"config": {"problem": name, "eval_cpus": eval_cpus, "budget_s": 2, "sandbox_timeout_s": 900,
                       "eval_python": sys.executable},
            "text": "```cpp\nint main(){}\n```", "parent": {}, "final_answer": None}


def test_pair_queue_serves_both_ahc_runs_in_arrival_order(monkeypatch, tmp_path):
    launched = []
    monkeypatch.setattr(shared_service, "stop_job", lambda token, process=None: None)
    monkeypatch.setenv("TTT_AHC_SCRATCH", str(tmp_path / "scratch"))
    (tmp_path / "scratch").mkdir()

    def launch(row, cpus):
        launched.append((json.loads(row["payload"])["config"]["problem"], tuple(cpus), Process(), dict(row)))
        return launched[-1][2]

    queue = SharedQueue(tmp_path / "pairs", [(18, 146), (19, 147)], launch=launch, start_dispatch=False)
    try:
        assert set(queue.health()["supported_problems"]) >= {"ac1", "ac2", "ahc039", "ahc058"}
        # One candidate owns a whole pair: single-CPU case leases belong to the weighted queue.
        with pytest.raises(ValueError, match="one 2-CPU worker"):
            queue.submit("run-a", "x", ahc_pair_payload(eval_cpus=1))
        for namespace, identity, name in (("run-a", "a0", "ahc039"), ("run-b", "b0", "ahc058"),
                                          ("run-a", "a1", "ahc039")):
            queue.submit(namespace, identity, ahc_pair_payload(name))
        queue.thread.start()
        eventually(lambda: len(launched) == 2)
        assert [(name, cpus) for name, cpus, _, _ in launched] == [("ahc039", (18, 146)), ("ahc058", (19, 147))]
        row = launched[0][3]
        assert queue._worker_environment(row) == {
            "TTT_AHC_SCRATCH_DIR": str(tmp_path / "scratch" / f"ttt-ahc-{row['token']}")}
        # Each worker removes its own scratch; the queue does it for a killed worker.
        leftover = tmp_path / "scratch" / f"ttt-ahc-{row['token']}" / "work"
        leftover.mkdir(parents=True)
        launched[0][2].returncode = -9
        eventually(lambda: len(launched) == 3)
        assert launched[2][:2] == ("ahc039", (18, 146)) and not leftover.parent.exists()
        assert queue.result("run-a", "a0") == {"error": "Evaluation worker exited without a result (status -9)"}
    finally:
        queue.close()


def test_pair_queue_keeps_serving_while_one_worker_cannot_be_reaped(monkeypatch, tmp_path):
    from evaluation import ahc_processes
    launched, stuck = [], set()
    monkeypatch.setenv("TTT_AHC_SCRATCH", str(tmp_path))

    def stop(token, process=None):
        if token in stuck:
            raise RuntimeError("Evaluation processes did not exit within 10s; CPU ownership retained")

    monkeypatch.setattr(shared_service, "stop_job", stop)
    monkeypatch.setattr(ahc_processes, "stop_owned_processes",
                        lambda variable, token, process=None, *, timeout_s=10: stop(token, process))

    def launch(row, cpus):
        launched.append((row["identity"], tuple(cpus), Process(), row["token"], row["sequence"]))
        return launched[-1][2]

    queue = SharedQueue(tmp_path / "pairs", [(18, 146), (19, 147)], launch=launch, start_dispatch=False)
    try:
        for identity in ("first", "second", "third", "fourth"):
            queue.submit("run", identity, ahc_pair_payload())
        queue.thread.start()
        eventually(lambda: len(launched) == 2)
        # The first candidate finished, but a child is stuck in uninterruptible I/O.
        stuck.add(launched[0][3])
        (queue.directory / f"job-{launched[0][4]}.result.json").write_text(json.dumps({
            "reward": asdict(RewardResult(reward=1, valid=True))}))
        launched[0][2].returncode = 0
        eventually(lambda: queue.health()["draining"] == 1)
        health = queue.health()
        assert health["failure"] is None and health["workers"] == 2
        assert queue.result("run", "first")["reward"]["valid"]
        # Its core is not reused; the other worker carries on with the queue.
        launched[1][2].returncode = 1
        eventually(lambda: len(launched) == 3)
        assert launched[2][:2] == ("third", (19, 147))
        assert queue.health()["draining"] == 1 and queue.health()["queued"] == 1
        stuck.clear()
        eventually(lambda: len(launched) == 4, timeout=10)
        assert launched[3][:2] == ("fourth", (18, 146)) and queue.health()["draining"] == 0
        assert queue.health()["failure"] is None
    finally:
        queue.close()


def test_pair_worker_runs_ahc_through_the_direct_evaluator(monkeypatch, tmp_path):
    from evaluation import ahc
    for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "OMP_NUM_THREADS",
                "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        monkeypatch.setenv(key, os.environ.get(key, ""))
    monkeypatch.delenv("TTT_SHARED_AHC_SOCKET", raising=False)
    monkeypatch.setenv("TTT_AHC_SCRATCH_DIR", str(tmp_path / "ttt-ahc-token"))
    calls = []

    def evaluate(self, problem, code, timeout_s):
        calls.append((self.python, self.budget_s, str(self.scratch), problem, code, timeout_s))
        return {"case_results": [{"absolute_score": 5, "judge_result": "ACCEPTED"}] * 150}

    monkeypatch.setattr(ahc.AHCDirectEvaluator, "evaluate", evaluate)
    result = execute_payload(ahc_pair_payload("ahc058"), [18, 146], enforce_affinity=False)
    assert result["valid"] and result["raw_score"] == 5 and result["code"] == "int main(){}"
    assert calls == [(sys.executable, 2, str(tmp_path / "ttt-ahc-token"), "ahc058", "int main(){}", 900)]
    assert os.environ["OMP_NUM_THREADS"] == "2"


def test_pair_client_sends_the_evaluation_interpreter_for_ahc_only(monkeypatch, tmp_path):
    monkeypatch.setattr(shared_service, "stop_job", lambda token, process=None: None)
    queue = SharedQueue(tmp_path / "pairs", [(18, 146)], launch=lambda row, cpus: Process())
    with tempfile.TemporaryDirectory(prefix="hd-pairs-", dir="/tmp") as directory:
        with SharedServer(str(Path(directory) / "broker.sock"), queue) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            clients = []
            try:
                for name in ("ahc039", "ac2"):
                    cfg = SimpleNamespace(problem=name, eval_cpus=2, budget_s=2, local_eval_workers=110,
                                          sandbox_timeout_s=900, eval_python="../env_cpp/bin/python3",
                                          shared_eval_socket=str(server.server_address))
                    clients.append(SharedEvaluator(cfg, tmp_path / name))
                    assert clients[-1].capacity == 1 and clients[-1].mode == "pairs"
                    assert ("eval_python" in clients[-1].config) == (name == "ahc039")
                    assert "local_eval_workers" not in clients[-1].config
                single = SimpleNamespace(problem="ahc058", eval_cpus=1, sandbox_timeout_s=900,
                                         shared_eval_socket=str(server.server_address))
                with pytest.raises(ValueError, match="two CPUs per worker"):
                    SharedEvaluator(single, tmp_path / "single")
            finally:
                for client in clients:
                    client.close()
                server.shutdown()
                thread.join(5)
                queue.close()


@pytest.mark.parametrize("name", ["erdos", "ahc039", "ahc058"])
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


@pytest.mark.parametrize("name,budget", [("ahc039", 10), ("ahc058", 2)])
def test_shared_ahc_reward_routes_case_budget_and_candidate_identity(monkeypatch, name, budget):
    for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "OMP_NUM_THREADS",
                "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        monkeypatch.setenv(key, os.environ.get(key, ""))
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
                    shared_service.send(connection, {"result": {"case_results": [
                        {"absolute_score": 5, "judge_result": "ACCEPTED"}] * 150}})

            thread = threading.Thread(target=serve)
            thread.start()
            monkeypatch.setenv("TTT_SHARED_AHC_SOCKET", endpoint)
            monkeypatch.setenv("TTT_SHARED_JOB_TOKEN", "candidate-token")
            request = {**payload(name, settings(name)), "text": "```cpp\nint main(){}\n```"}
            result = execute_payload(request, [0], enforce_affinity=False)
            assert result["valid"] and result["raw_score"] == 5
            assert len(result["metrics"]["ahc_case_results"]) == 150
            thread.join(5)
        assert observed == [{"problem": name, "code": "int main(){}", "budget_s": budget,
                             "eval_cpus": 1, "timeout_s": 530, "shared_job_token": "candidate-token"}]


@pytest.mark.parametrize("name,budget", [("ahc039", 10), ("ahc058", 2)])
def test_shared_ahc_executes_same_150_cases_with_cpu_admission(monkeypatch, tmp_path, name, budget):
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
    (cache / "tester_binaries" / f"{name}_tester").touch()
    for key, value in {"ALE_BENCH_CACHE": str(cache), "TTT_AHC_JOB_TOKEN": "test-job",
                       "TTT_AHC_OWNER": "test-owner", "TTT_CPU_BROKER_SOCKET": "fixture",
                       "TTT_SHARED_JOB_TOKEN": "test-job"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(case_runner, "run_compile_container", compile_program)
    monkeypatch.setattr(case_runner, "run_single_case_remote", run_case)
    monkeypatch.setattr(case_runner, "time", SimpleNamespace(perf_counter=time.perf_counter, sleep=lambda _: None))
    request, result = tmp_path / "request.json", tmp_path / "result.json"
    request.write_text(json.dumps({"problem": name, "code": "int main(){}", "budget_s": budget, "eval_cpus": 1}))
    evaluate_file(request, result, "mocked-no-ray-server")
    assert reservations == [0, 1]
    assert len(compiled) == 1 and len(leases) == 151
    assert sorted(cases) == [(name, budget, i) for i in range(150)]
    output = json.loads(result.read_text())
    assert len(output["case_results"]) == 150
    assert all(case["judge_result"] == "ACCEPTED" for case in output["case_results"])
    assert case_runner.run_compile_container is compile_program
    assert case_runner.run_single_case_remote is run_case
