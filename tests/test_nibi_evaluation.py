"""Local fault injection only: these tests never connect to Nibi."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import getpass
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

from evaluation.nibi import DEFAULT_JOBS, NibiEvaluator, SSHTransport, partial_rollouts, source_bundle
from evaluation import nibi_worker as worker
from experiment_io import save_rollout_artifacts
from problems.base import ParentContext, RewardResult


ROOT = Path(__file__).resolve().parents[1]
CODE = "```python\ndef propose_candidate(): return [1.0, 2.0, 1.0]\n```"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("Tests must not invoke SSH")
    monkeypatch.setattr(SSHTransport, "_call", reject)
    monkeypatch.setattr(SSHTransport, "rpc", reject)


def config(**overrides):
    values = dict(problem="ac1", problem_type="ac1", advantage_mode="hinge", eval_cpus=2,
                  budget_s=1, sandbox_timeout_s=10, fail_score=0, ac1_ttt_rollouts=True,
                  nibi_jobs=DEFAULT_JOBS, nibi_memory_mb=2048, nibi_outage_s=1,
                  nibi_host="test", nibi_python=sys.executable, nibi_root="/test")
    return SimpleNamespace(**(values | overrides))


def request(identity="step0-group0-rollout0", code=CODE, **cfg):
    payload = dict(config=dict(problem_type="ac1", advantage_mode="hinge", eval_cpus=2,
                              fail_score=0, ac1_ttt_rollouts=True, sandbox_timeout_s=10,
                              verification_timeout_s=10, eval_memory_mb=2048, **cfg),
                   response=code, final_answer=code, parent=asdict(ParentContext()), deployment="test")
    return dict(id=identity, payload=payload, digest=worker.digest(payload), allocation="1", created=time.time())


class SpoolTransport:
    timeout = 0.1

    def __init__(self, root):
        self.root = root
        self.lose_upload = False
        self.lose_download = False
        self.offline = False
        self.execute_tasks = False
        self.attempts = Counter()

    def bootstrap(self):
        pass

    def rpc(self, payload):
        if self.offline:
            raise OSError("simulated disconnected transport")
        if payload["action"] == "stop_idle":
            return worker.stop_idle(self.root, payload["contract"])
        if payload["action"] == "retire_idle":
            return worker.retire_idle(self.root, payload["runs"])
        if payload["action"] == "start":
            worker.publish(self.root / "contract.json", payload["contract"], immutable=True)
            self.allocations = [{"job": job, "slots": (50 if i < 4 else 30)}
                                for i, job in enumerate(DEFAULT_JOBS.split(","))]
            worker.publish(self.root / "allocations.json", self.allocations, immutable=True)
            return dict(allocations=self.allocations, states=["ready"] * 7)
        for row in payload["requests"]:
            worker.ingest(self.root, row)
        if self.lose_upload:
            self.lose_upload = False
            raise OSError("upload accepted but acknowledgement lost")
        if self.execute_tasks:
            self.complete()
        with patch.object(worker, "pool_health", return_value="ready"):
            reply = worker.sync(self.root, [], payload["wanted"])
        if self.lose_download:
            self.lose_download = False
            raise OSError("download interrupted")
        return reply

    def complete(self):
        for row in self.allocations:
            while (directory := worker.claim(self.root, row["job"], 0)) is not None:
                req = worker.read(directory / "request.json")
                self.attempts[req["id"]] += 1
                result = RewardResult(reward=1.0, raw_score=2.0, valid=True, parsed=True,
                                      ran=True, construction=[1.0], code=CODE)
                worker.publish(directory / "result.json", dict(
                    id=req["id"], digest=req["digest"], reward=asdict(result)), immutable=True)


def client(tmp_path, transport, **cfg):
    # Drive individual synchronization boundaries deterministically in these tests.
    with patch.object(NibiEvaluator, "_run", return_value=None):
        return NibiEvaluator(config(**cfg), tmp_path / "run", transport_factory=lambda *args: transport)


def test_lost_ack_disconnect_and_restart_do_not_repeat_execution(tmp_path):
    transport = SpoolTransport(tmp_path / "cluster")
    evaluator = client(tmp_path, transport)
    identity = "step0-group0-rollout0"
    first = evaluator.submit(identity, CODE, ParentContext(), CODE)
    transport.lose_upload = True
    with pytest.raises(OSError):
        evaluator._synchronize()
    transport.complete()  # Worker finishes while the trainer cannot reach Nibi.
    assert not first.done()
    evaluator.close()

    resumed = client(tmp_path, transport)
    try:
        result = resumed.submit(identity, CODE, ParentContext(), CODE)
        transport.lose_download = True
        with pytest.raises(OSError):
            resumed._synchronize()
        assert not result.done()
        resumed._synchronize()
        assert result.result().valid
        assert transport.attempts == {identity: 1}
        assert resumed.submit(identity, CODE, ParentContext(), CODE) is result
    finally:
        resumed.close()
    cached = client(tmp_path, transport)
    try:
        assert cached.submit(identity, CODE, ParentContext(), CODE).result().valid
        assert transport.attempts == {identity: 1}
    finally:
        cached.close()


def test_all_seven_allocations_receive_capacity_proportional_work(tmp_path):
    transport = SpoolTransport(tmp_path / "cluster")
    evaluator = client(tmp_path, transport)
    try:
        for i in range(580):
            evaluator.submit(f"step0-group0-rollout{i}", CODE, ParentContext(), CODE)
        counts = Counter(row["allocation"] for row in evaluator.requests.values())
        assert list(counts.values()) == [100, 100, 100, 100, 60, 60, 60]
        assert evaluator.capacity == 290
    finally:
        evaluator.close()


def test_changed_input_result_identity_and_concurrent_controller_rejected(tmp_path):
    transport = SpoolTransport(tmp_path / "cluster")
    evaluator = client(tmp_path, transport)
    try:
        identity = "step0-group0-rollout0"
        evaluator.submit(identity, CODE, ParentContext(), CODE)
        with pytest.raises(worker.InfrastructureError, match="inputs changed"):
            evaluator.submit(identity, CODE + "# change", ParentContext(), CODE)
        with pytest.raises(worker.InfrastructureError, match="Another controller"):
            client(tmp_path, transport)
        req = evaluator.requests[identity]
        with pytest.raises(worker.InfrastructureError, match="identity mismatch"):
            evaluator._reward(req, dict(id=identity, digest="wrong"))
        with pytest.raises(worker.InfrastructureError, match="not requeued"):
            evaluator._reward(req, dict(id=identity, digest=req["digest"], error="worker lost"))
    finally:
        evaluator.close()
    with pytest.raises(worker.InfrastructureError, match="Immutable"):
        client(tmp_path, transport, sandbox_timeout_s=11)


def test_atomic_claim_and_dead_worker_are_never_reclaimed(tmp_path):
    req = request()
    worker.ingest(tmp_path, req)
    with ThreadPoolExecutor(8) as pool:
        claims = list(pool.map(lambda rank: worker.claim(tmp_path, "1", rank), range(8)))
    directory, = [path for path in claims if path is not None]
    worker.ingest(tmp_path, req)
    assert worker.claim(tmp_path, "1", 9) is None
    worker.publish(tmp_path / "contract.json", dict(config=req["payload"]["config"]))
    worker.publish(directory / "started.json", dict(time=time.time() - 1000))
    with patch.object(worker, "pool_health", return_value="ready"):
        worker.publish(tmp_path / "allocations.json", [])
        assert "will not be repeated" in worker.sync(tmp_path, [], [req["id"]])["fatal"]
    assert not (directory / "result.json").exists()


@pytest.mark.parametrize("memory,slots", [("600G", 50), ("6G", 2), ("6144M", 2)])
def test_capacity_uses_allocated_memory_not_ambiguous_squeue_column(memory, slots):
    record = (f"JobId=1 UserId={getpass.getuser()}(123) JobState=RUNNING NumNodes=1 "
              f"NumCPUs=100 NodeList=c506 AllocTRES=cpu=100,mem={memory},node=1")
    assert worker.allocation_capacity(record, "1", 2, 2048)["slots"] == slots
    with pytest.raises(worker.InfrastructureError):
        worker.allocation_capacity(record.replace("RUNNING", "PENDING"), "1", 2, 2048)


@pytest.mark.parametrize("backend", ["nibi", "vulcan"])
@pytest.mark.parametrize("problem,code,construction", [
    ("ac1", CODE, [1., 2., 1.]),
    ("ac2", CODE.replace("propose_candidate", "construct_function"), [1., 2., 1.]),
    ("erdos", "```python\ndef run(): return ([0.5] * 4, 0.5, 4)\n```", [0.5] * 4),
])
def test_frozen_bundle_executes_real_candidate_and_independent_verifier(tmp_path, backend, problem, code, construction):
    from problems.registry import get_problem

    bundle = tmp_path / "code"
    for name, content in source_bundle(backend).items():
        path = bundle / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    spool = tmp_path / "spool"
    req = request(code=code)
    req["payload"]["config"].update(problem=problem, problem_type=problem, advantage_mode="entropic")
    req["digest"] = worker.digest(req["payload"])
    worker.ingest(spool, req)
    directory = worker.claim(spool, "1", 0)
    env = dict(os.environ, PYTHONPATH="", CUDA_VISIBLE_DEVICES="")
    run = subprocess.run([sys.executable, "-m", f"evaluation.{backend}_worker", "evaluate", str(directory)],
                         cwd=bundle, env=env, capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    outcome = worker.read(directory / "outcome.json")
    assert outcome["valid"], outcome
    local = get_problem(problem, req["payload"]["config"]).compute_reward(code, ParentContext(), 10)
    assert outcome["raw_score"] == pytest.approx(local.raw_score)
    assert outcome["reward"] == pytest.approx(local.reward)
    assert outcome["construction"] == construction


def test_program_timeout_is_terminal_and_next_task_runs(tmp_path):
    attempts = tmp_path / "attempts"
    code = (f"```python\nfrom pathlib import Path\nimport time\ndef propose_candidate():\n"
            f"    with Path({str(attempts)!r}).open('a') as f: f.write('once\\n')\n"
            "    time.sleep(60)\n    return [1.0]\n```")
    req = request(code=code)
    req["payload"]["config"]["sandbox_timeout_s"] = 1
    req["digest"] = worker.digest(req["payload"])
    worker.ingest(tmp_path, req)
    directory = worker.claim(tmp_path, "1", 0)
    worker.execute(directory)
    result = worker.read(directory / "result.json")
    assert result["reward"]["failure_kind"] == "timeout", result
    worker.ingest(tmp_path, req)
    assert worker.claim(tmp_path, "1", 0) is None
    assert attempts.read_text() == "once\n"
    worker.ingest(tmp_path, request("step0-group0-rollout1"))
    directory = worker.claim(tmp_path, "1", 0)
    worker.execute(directory)
    assert worker.read(directory / "result.json")["reward"]["valid"]


def test_verifier_failure_is_infrastructure_not_zero_reward():
    from problems.ac_inequalities import ACInequalities
    problem = ACInequalities(dict(problem_type="ac1", isolate_eval=True, verification_timeout_s=1))
    with patch("problems.ac_inequalities.run_code", return_value={"ok": False, "error": "timeout"}):
        with pytest.raises(worker.InfrastructureError, match="verifier failed"):
            problem.score([1.0], "")


def test_outage_keeps_pending_work_and_collects_after_reconnection(tmp_path):
    transport = SpoolTransport(tmp_path / "cluster")
    evaluator = client(tmp_path, transport, nibi_outage_s=0.03)
    evaluator.poll_s = 0.01
    future = evaluator.submit("step0-group0-rollout0", CODE, ParentContext(), CODE)
    evaluator._synchronize()
    transport.offline = True
    runner = threading.Thread(target=evaluator._run)
    runner.start()
    try:
        time.sleep(0.1)
        assert runner.is_alive()
        assert not future.done()
        assert list((transport.root / "queue").glob("*/*"))
        transport.complete()
        transport.offline = False
        assert future.result(timeout=2).valid
        assert transport.attempts == {"step0-group0-rollout0": 1}
    finally:
        evaluator.close()
        runner.join(2)
    assert not runner.is_alive()


def test_partial_prefixes_preserve_empty_parent_selection_and_reject_holes(tmp_path):
    cfg = SimpleNamespace(groups_per_step=2, group_size=3)
    directory = tmp_path / "step00"
    directory.mkdir()
    worker.publish(directory / "step00.parents.json", {})
    assert partial_rollouts(tmp_path, 0, cfg) == []
    for group, index in [(0, 0), (0, 1), (1, 0)]:
        save_rollout_artifacts(tmp_path, 0, group, index, CODE, prompt_text="prompt",
                               response_token_ids=[1], pending_meta=dict(
                                   step=0, group=group, parent_group=group, rollout=index,
                                   n_response_tokens=1, status="evaluation_pending"))
    rows = partial_rollouts(tmp_path, 0, cfg)
    assert [(row["meta"]["group"], row["meta"]["rollout"]) for row in rows] == [(0, 0), (0, 1), (1, 0)]
    (directory / "step00_group00_rollout000.meta.json").unlink()
    with pytest.raises(worker.InfrastructureError, match="coordinates"):
        partial_rollouts(tmp_path, 0, cfg)


def test_cli_enables_nibi_without_local_affinity_or_connection(monkeypatch):
    from runtime.configuration import load_config
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--problem", "ac1", "--advantage-mode", "hinge",
                                    "--evaluation-backend", "nibi", "--generation-backend", "hf", "--no-train"])
    with patch.dict(os.environ, {"AVAILABLE_GPUS": "0,1", "HF_HUB_OFFLINE": "1"}, clear=True), \
            patch("runtime.gpu_runtime.query_gpu_memory", return_value={}), \
            patch("runtime.configuration._isolated_evaluation_cpu_ids", side_effect=AssertionError("local affinity")):
        cfg, merged = load_config()
    assert cfg.evaluation_backend == "nibi"
    assert cfg.nibi_jobs == DEFAULT_JOBS
    assert merged["advantage_mode"] == "hinge"


def test_repeated_bootstrap_launches_one_pool_per_allocation(tmp_path):
    cfg = request()["payload"]["config"]
    contract = dict(config=cfg, jobs=DEFAULT_JOBS.split(","), deployment="test")

    def scontrol(args, **kwargs):
        return (f"JobId={args[-1]} UserId={getpass.getuser()}(1) JobState=RUNNING "
                "NumNodes=1 NodeList=c506 AllocTRES=cpu=100,mem=600G "
                "RunTime=00:00:00 TimeLimit=1-00:00:00")

    with patch.object(worker.subprocess, "check_output", side_effect=scontrol), \
            patch.object(worker.subprocess, "Popen") as spawn:
        worker.start(tmp_path, contract)
        worker.start(tmp_path, contract)
    assert spawn.call_count == 7
    assert all(call.kwargs["start_new_session"] for call in spawn.call_args_list)
    assert worker.remaining_seconds("RunTime=1-00:00:10 TimeLimit=2-00:00:00") == 86390


@pytest.mark.parametrize("restored_count,step", [(0, 0), (1, 0), (3, 2), (4, 2)])
@pytest.mark.parametrize("backend", ["nibi", "mixed"])
def test_train_step_resume_generates_only_missing_rollouts(tmp_path, restored_count, step, backend):
    from orchestrator import train_step
    from problems.ac_inequalities import ACInequalities
    from problems.base import SeedState
    from search.sampler import PUCTSampler

    values = yaml.safe_load((ROOT / "configs/ac1.yaml").read_text())
    values.update(vars(config()))
    values.update(groups_per_step=2, group_size=2, no_train=True, evaluation_gpu_id=None,
                  evaluation_backend=backend, evaluation_shares_generation=False,
                  generation_backend="vllm", max_new_tokens=20, max_saved_construction=0,
                  rollout_prompt_revision="test")
    cfg = SimpleNamespace(**values)
    if backend == "mixed":
        cfg.evaluation = dict(local=False, nibi=DEFAULT_JOBS.split(","), vulcan=DEFAULT_JOBS.split(","))
        cfg.evaluation_remotes = {name: {"nibi_host": name} for name in ("nibi", "vulcan")}
    seeds = [SeedState(code=CODE, value=0.5, raw_score=2, construction=[1.0] * 1000) for _ in range(2)]
    sampler = PUCTSampler(2, seed_states=seeds, ac1_ttt_rollouts=True)
    checkpoint = deepcopy(sampler.state_dict())
    transport = SpoolTransport(tmp_path / "cluster")
    transport.execute_tasks = True
    vulcan_transport = SpoolTransport(tmp_path / "vulcan")
    vulcan_transport.execute_tasks = True
    run = tmp_path / "run"
    generated = []

    class Generator:
        def __init__(self, interrupt):
            self.interrupt = interrupt
            self.options = []

        def iter_group_jobs(self, **options):
            self.options.append(options)
            count = 0
            for group, remaining in enumerate(options["counts_by_group"]):
                for _ in range(remaining):
                    if self.interrupt and count == restored_count:
                        raise RuntimeError("simulated training interruption")
                    generated.append(group)
                    count += 1
                    yield group, [(CODE, [1])]
            if self.interrupt:
                raise RuntimeError("simulated training interruption")

    def run_step(generator, pending):
        problem = ACInequalities(values)
        def remote_factory(remote_cfg, directory, **kwargs):
            selected = vulcan_transport if remote_cfg.evaluation_backend == "vulcan" else transport
            with patch.object(NibiEvaluator, "_run", return_value=None):
                client = NibiEvaluator(remote_cfg, directory, transport_factory=lambda *args: selected, **kwargs)
            original_submit = client.submit

            def submit(identity, text, parent, final_answer=None):
                # A published evaluation must already have committed local artifacts.
                coords = [int(part.removeprefix(prefix)) for part, prefix in zip(
                    identity.split("-"), ("step", "group", "rollout"))]
                s, g, r = coords
                base = run / f"step{s:02d}" / f"step{s:02d}_group{g:02d}_rollout{r:03d}"
                assert base.with_suffix(".meta.json").exists()
                assert base.with_suffix(".tokens.zlib").exists()
                future = original_submit(identity, text, parent, final_answer)
                client._synchronize()
                return future

            client.submit = submit
            return client

        if backend == "mixed":
            from evaluation.routing import EvaluationRouter
            evaluator = EvaluationRouter(cfg, run, evaluator_factory=remote_factory)
        else:
            evaluator = remote_factory(cfg, run)
        problem._nibi_evaluator = evaluator
        try:
            with patch("orchestrator._rollout_code_input", return_value=(CODE, None)), \
                    patch("generation.gen_workers.render_chat_prompt", return_value="test prompt"), \
                    patch.object(problem, "compute_reward", side_effect=AssertionError("local eval forbidden")):
                return train_step(None, None, None, sampler, None, step, cfg, run, problem,
                                  generator, pending_artifacts=pending, sample_base_policy=True)
        finally:
            evaluator.close()

    with pytest.raises(RuntimeError, match="simulated training interruption"):
        run_step(Generator(True), None)
    assert len(generated) == restored_count
    pending = partial_rollouts(run, step, cfg)
    assert len(pending) == restored_count
    sampler.load_state_dict(checkpoint)
    generator = Generator(False)
    stats = run_step(generator, pending)
    assert len(generated) == 4
    assert stats["planned_rollouts"] == 4
    assert stats["evaluation_backend"] == backend
    attempts = transport.attempts + vulcan_transport.attempts
    assert sum(attempts.values()) == 4
    assert set(attempts.values()) == {1}
    if restored_count == 4:
        assert generator.options == []
    else:
        expected = [2 - min(2, restored_count), 2 - max(0, restored_count - 2)]
        assert generator.options[0]["counts_by_group"] == expected
        assert generator.options[0].get("seed_epoch", 0) == restored_count
    assert not (run / "_restarted_steps").exists()


def test_resumed_generation_uses_fresh_seed_namespace():
    from generation.gen_workers import _vllm_rollout_seed
    original = {_vllm_rollout_seed(42, 3, 0, index, 0) for index in range(400)}
    resumed = {_vllm_rollout_seed(42, 3, 0, index, 0, seed_epoch=127) for index in range(273)}
    assert original.isdisjoint(resumed)


def test_completed_results_remain_collectable_after_pool_exit(tmp_path):
    transport = SpoolTransport(tmp_path / "cluster")
    evaluator = client(tmp_path, transport)
    try:
        future = evaluator.submit("step0-group0-rollout0", CODE, ParentContext(), CODE)
        evaluator._synchronize()
        transport.complete()
        worker.publish(transport.root / "stop.json", {})
        with patch.object(worker, "pool_health", side_effect=AssertionError("dead pool must not block completed results")):
            reply = worker.start(transport.root, evaluator.contract, recover=True)
            assert reply["states"] == ["retained"] * 7
            result = worker.sync(transport.root, [], list(evaluator.requests))
            assert result["results"][0]["id"] == "step0-group0-rollout0"
        evaluator._synchronize()
        assert future.result().valid
    finally:
        evaluator.close()


def test_finished_step_releases_memory_but_retains_cached_result(tmp_path):
    transport = SpoolTransport(tmp_path / "cluster")
    transport.execute_tasks = True
    evaluator = client(tmp_path, transport)
    identity = "step0-group0-rollout0"
    try:
        future = evaluator.submit(identity, CODE, ParentContext(), CODE)
        evaluator._synchronize()
        assert future.result().valid
        evaluator.release({future})
        assert evaluator.pending == evaluator.requests == {}
        assert evaluator.submit(identity, CODE, ParentContext(), CODE).result().valid
        assert transport.attempts == {identity: 1}
    finally:
        evaluator.close()


def test_stopping_before_first_rollout_releases_idle_pool(tmp_path):
    transport = SpoolTransport(tmp_path / "cluster")
    evaluator = client(tmp_path, transport)
    evaluator.close()
    assert (transport.root / "stop.json").exists()


def test_evaluator_lives_beyond_model_loading_cleanup():
    import orchestrator
    closed = []

    def training(startup, run_resources=None):
        (run_resources if run_resources is not None else startup).callback(lambda: closed.append(True))
        startup.close()
        assert not closed, "Model loading cleanup stopped the evaluator before training"

    with patch.object(orchestrator, "_main", side_effect=training):
        orchestrator.main()
    assert closed == [True]


class AllocationSimulator:
    """Reserve real spool files against a simulated exclusive Slurm allocation."""

    def __init__(self, root):
        self.root = root
        self.owners = {}
        self.fail_job = None
        self.transports = []

    def reap_stopped_pools(self):
        for job, root in list(self.owners.items()):
            if (root / "stop.json").exists():
                worker.publish(root / "pools" / job / "supervisor.json",
                               {"time": time.time(), "error": "srun exited 0"})
                self.owners.pop(job)

    def factory(self, cfg, identity, files):
        simulator = self

        class Transport:
            timeout = 0.1
            root = simulator.root / "runs" / identity

            def bootstrap(self):
                pass

            def rpc(self, payload):
                if payload["action"] == "retire_idle":
                    result = worker.retire_idle(self.root, payload["runs"])
                elif payload["action"] == "stop_idle":
                    result = worker.stop_idle(self.root, payload["contract"])
                elif payload["action"] == "start":
                    def scontrol(args, **kwargs):
                        return (f"JobId={args[-1]} UserId={getpass.getuser()}(1) JobState=RUNNING "
                                "NumNodes=1 NodeList=c506 AllocTRES=cpu=4,mem=6G "
                                "RunTime=00:00:00 TimeLimit=1-00:00:00")

                    def spawn(command, **kwargs):
                        root, job = Path(command[-2]), command[-1]
                        directory = root / "pools" / job
                        simulator.reap_stopped_pools()
                        if job in simulator.owners or job == simulator.fail_job:
                            (directory / "srun.log").write_text("srun: Requested nodes are busy")
                            worker.publish(directory / "supervisor.json",
                                           {"time": time.time(), "error": "srun exited 1"})
                        else:
                            simulator.owners[job] = root
                            worker.publish(directory / "supervisor.json", {"time": time.time()})
                            for rank in range(2):
                                worker.publish(directory / f"rank-{rank}.json",
                                               {"cpus": [rank * 2, rank * 2 + 1]})
                        return SimpleNamespace(pid=123)

                    with patch.object(worker.subprocess, "check_output", side_effect=scontrol), \
                            patch.object(worker.subprocess, "Popen", side_effect=spawn):
                        result = worker.start(self.root, payload["contract"], recover=payload["recover"])
                else:
                    raise AssertionError(f"Unexpected transport action: {payload['action']}")
                simulator.reap_stopped_pools()
                return result

        transport = Transport()
        self.transports.append(transport)
        return transport

    def client(self, path):
        with patch.object(NibiEvaluator, "_run", return_value=None):
            return NibiEvaluator(config(), path, transport_factory=self.factory)


def test_plain_restart_reclaims_pools_left_by_legacy_interrupted_startup(tmp_path):
    simulator = AllocationSimulator(tmp_path / "cluster")
    runs = tmp_path / "trainer" / "runs"
    old = simulator.client(runs / "old")
    old_root = old.transport.root
    # Reproduce the previous implementation: the trainer exits but its pool stays.
    with patch.object(old, "_stop_idle_workers", return_value=None):
        old.close()
    assert len(simulator.owners) == 7
    with patch.object(NibiEvaluator, "_release_abandoned_startups", return_value=None), \
            patch.object(NibiEvaluator, "_stop_idle_workers", return_value=None):
        with pytest.raises(worker.InfrastructureError, match="Requested nodes are busy"):
            simulator.client(runs / "failed-attempt")
    failed_root = simulator.transports[-1].root

    restarted = simulator.client(runs / "restarted")
    try:
        assert (old_root / "stop.json").exists()
        assert (failed_root / "stop.json").exists()
        assert set(simulator.owners.values()) == {restarted.transport.root}
        assert len(simulator.owners) == 7
    finally:
        restarted.close()
    assert simulator.owners == {}


@pytest.mark.parametrize("has_work", [False, True])
def test_restart_does_not_take_pools_from_live_controller_or_saved_work(tmp_path, has_work):
    simulator = AllocationSimulator(tmp_path / "cluster")
    runs = tmp_path / "trainer" / "runs"
    old = simulator.client(runs / "old")
    try:
        if has_work:
            old.submit("step0-group0-rollout0", CODE, ParentContext(), CODE)
            old.close()
        with pytest.raises(worker.InfrastructureError, match="Requested nodes are busy"):
            simulator.client(runs / "new")
        assert not (old.transport.root / "stop.json").exists()
        assert set(simulator.owners.values()) == {old.transport.root}
    finally:
        if not has_work:
            old.close()


def test_failed_startup_releases_successfully_started_sibling_pools(tmp_path):
    simulator = AllocationSimulator(tmp_path / "cluster")
    simulator.fail_job = DEFAULT_JOBS.split(",")[3]
    with pytest.raises(worker.InfrastructureError, match="Slurm output:"):
        simulator.client(tmp_path / "run")
    assert simulator.owners == {}
    assert (simulator.transports[-1].root / "stop.json").exists()


def test_idle_cleanup_refuses_remote_work_even_without_local_requests(tmp_path):
    simulator = AllocationSimulator(tmp_path / "cluster")
    runs = tmp_path / "trainer" / "runs"
    old = simulator.client(runs / "old")
    worker.ingest(old.transport.root, request())
    with patch.object(old, "_stop_idle_workers", return_value=None):
        old.close()
    with pytest.raises(worker.InfrastructureError, match="Remote work exists"):
        simulator.client(runs / "new")
    assert not (old.transport.root / "stop.json").exists()
    assert (old.transport.root / "tasks" / "step0-group0-rollout0" / "request.json").exists()


def test_fresh_nibi_relaunch_within_same_minute_gets_unique_directory(tmp_path):
    from experiment_io import make_experiment_dir
    cfg = config(evaluation_backend="nibi")
    with patch("experiment_io.time.strftime", return_value="1204-1048"):
        first = make_experiment_dir(cfg, root=tmp_path, config_dict={})
        second = make_experiment_dir(cfg, root=tmp_path, config_dict={})
    assert first != second
    assert first.is_dir() and second.is_dir()


def test_second_interrupt_during_cleanup_does_not_block_next_launch(tmp_path):
    simulator = AllocationSimulator(tmp_path / "cluster")
    runs = tmp_path / "trainer" / "runs"
    old = simulator.client(runs / "old")
    with patch.object(old, "_fail", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            old.close()
    assert old.lock_file.closed
    assert len(simulator.owners) == 7
    restarted = simulator.client(runs / "new")
    try:
        assert set(simulator.owners.values()) == {restarted.transport.root}
    finally:
        restarted.close()

