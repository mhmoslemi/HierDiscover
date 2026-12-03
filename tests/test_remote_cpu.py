"""AC1 multi-cluster dispatch; no SSH, Slurm, or notification connections."""

import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import yaml

from config_validation import validate_problem_config
from evaluation.remote_cpu import RemoteCpuEvaluator
from evaluation.sandbox import run_code
from evaluation.vulcan import VulcanEvaluationError
from problems.ac_inequalities import ACInequalities, evaluate_sequence_ac1
from problems.base import ParentContext


def orchestrator_functions(*names):
    nodes = [node for node in ast.parse(Path("orchestrator.py").read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"setting_log_only": lambda *args, **kwargs: None}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "orchestrator.py", "exec"), namespace)
    return namespace


class Endpoint:
    def __init__(self, name, jobs, capacity):
        self.cluster_name = self.host = self.nodes = name
        self.job_ids = jobs
        self.capacity = capacity
        self.run_code = Mock(return_value={"ok": True, "value": [1.0, 2.0, 1.0], "stdout": ""})
        self.bind_run = Mock()
        self.notify_step_best = Mock()
        self.notify_error_on_exit = Mock(return_value=False)
        self.close = Mock()


class RemoteCpuTests(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load(Path("configs/ac1.yaml").read_text())
        original_popen = subprocess.Popen

        def local_process(command, *args, **kwargs):
            if isinstance(command, str) or Path(str(command[0])).name in {"ssh", "srun", "scancel"}:
                raise AssertionError("Remote connections are forbidden in these tests")
            return original_popen(command, *args, **kwargs)

        self.guard = patch("subprocess.Popen", side_effect=local_process)
        self.guard.start()
        self.addCleanup(self.guard.stop)
        self.network = patch("urllib.request.urlopen", side_effect=AssertionError("No network allowed"))
        self.network.start()
        self.addCleanup(self.network.stop)

    def remote(self, vulcan_slots=50, nibi_slots=90):
        vulcan = Endpoint("Vulcan", [2734895], vulcan_slots)
        nibi = Endpoint("Nibi", [29409241, 29409056, 29409057], nibi_slots)
        with patch("evaluation.remote_cpu.VulcanEvaluator", return_value=vulcan) as factory:
            factory.for_nibi.return_value = nibi
            remote = RemoteCpuEvaluator(self.cfg)
            factory.assert_called_once_with(self.cfg)
            factory.for_nibi.assert_called_once_with(self.cfg)
        self.addCleanup(remote.close)
        return remote, vulcan, nibi

    def test_full_capacity_is_used_before_any_evaluation_finishes(self):
        remote, vulcan, nibi = self.remote()
        reached, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        lock, active, maximum, visits = threading.Lock(), Counter(), Counter(), Counter()

        def evaluation(index):
            with remote.evaluation_slot() as client:
                site = client.cluster_name
                with lock:
                    active[site] += 1
                    visits[site] += 1
                    maximum[site] = max(maximum[site], active[site])
                    if sum(active.values()) == 140:
                        reached.set()
                release.wait(5)
                with lock:
                    active[site] -= 1
                return index

        with ThreadPoolExecutor(140) as pool:
            futures = [pool.submit(evaluation, index) for index in range(400)]
            try:
                self.assertTrue(reached.wait(3), "The initial wave must fill all 140 slots")
                self.assertEqual(maximum, {"Vulcan": 50, "Nibi": 90})
            finally:
                release.set()
            self.assertEqual([future.result(timeout=3) for future in futures], list(range(400)))
        self.assertEqual(remote.capacity, 140)
        self.assertEqual(visits.total(), 400)

    def test_free_cluster_takes_more_work_while_other_cluster_is_busy(self):
        remote, vulcan, nibi = self.remote(1, 1)
        occupied, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def slow():
            with remote.evaluation_slot() as client:
                self.assertIs(client, vulcan)
                occupied.set()
                release.wait(3)

        def fast():
            with remote.evaluation_slot() as client:
                return client.cluster_name

        with ThreadPoolExecutor(3) as pool:
            pending = pool.submit(slow)
            try:
                self.assertTrue(occupied.wait(1))
                self.assertEqual([pool.submit(fast).result(timeout=1) for _ in range(20)], ["Nibi"] * 20)
            finally:
                release.set()
            pending.result(timeout=1)

    def test_actual_ac1_candidate_and_verifier_stay_remote_on_same_cluster(self):
        remote, vulcan, nibi = self.remote(1, 1)
        attempts = []

        def sandbox(site, code, entrypoint, timeout_s, **kwargs):
            attempts.append((site, entrypoint, timeout_s))
            return run_code(code, entrypoint, 30 if timeout_s is None else timeout_s, **kwargs)

        vulcan.run_code.side_effect = lambda *args, **kwargs: sandbox("vulcan", *args, **kwargs)
        nibi.run_code.side_effect = lambda *args, **kwargs: sandbox("nibi", *args, **kwargs)
        cfg = {**self.cfg, "sandbox_timeout_s": 30, "ac1_ttt_rollouts": True, "advantage_mode": "hinge"}
        with patch("evaluation.remote_cpu.RemoteCpuEvaluator", return_value=remote):
            problem = ACInequalities(cfg)
        namespace = orchestrator_functions("_evaluation_pool", "_standard_evaluation_pool")
        executor, evaluate, stats = namespace["_evaluation_pool"](SimpleNamespace(**cfg), problem, 2, 0, None)
        parent = ParentContext(construction=[1.0, 2.0, 1.0])
        text = "```python\ndef propose_candidate():\n    return [1.0, 2.0, 1.0]\n```"
        try:
            with patch("problems.base.run_code", side_effect=AssertionError("Local sandbox used")), \
                    patch("problems.ac_inequalities.run_code", side_effect=AssertionError("Local verifier used")):
                values = [executor.submit(evaluate, text, parent).result(timeout=10) for _ in range(2)]
        finally:
            executor.shutdown()
        self.assertEqual([value.evaluation_site for value in values], ["vulcan", "nibi"])
        self.assertTrue(all(value.valid for value in values))
        self.assertEqual(values[0].raw_score, evaluate_sequence_ac1([1.0, 2.0, 1.0]))
        self.assertEqual(values[0].reward, values[1].reward)
        self.assertEqual(attempts, [("vulcan", "propose_candidate", 30), ("vulcan", "verify", None),
                                    ("nibi", "propose_candidate", 30), ("nibi", "verify", None)])
        self.assertEqual(stats["evaluation_workers"], 2)
        self.assertEqual(stats["evaluation_cpu_count"], 4)

    def test_exceptions_release_capacity_and_never_become_zero_rewards(self):
        remote, vulcan, nibi = self.remote(1, 1)
        vulcan.run_code.side_effect = VulcanEvaluationError("transport interrupted")
        with self.assertRaisesRegex(VulcanEvaluationError, "transport interrupted"):
            with remote.evaluation_slot() as client:
                self.assertIs(client, vulcan)
                remote.run_code("source", "run", 30)
        with remote.evaluation_slot() as client:
            self.assertIs(client, nibi)
        with remote.evaluation_slot() as client:
            self.assertIs(client, vulcan)

    def test_close_unblocks_waiting_dispatch_and_closes_both_clients(self):
        remote, vulcan, nibi = self.remote(1, 1)
        waiting = threading.Event()

        def next_slot():
            waiting.set()
            with remote.evaluation_slot():
                self.fail("A closed evaluator must not dispatch work")

        with remote.evaluation_slot():
            with ThreadPoolExecutor(2) as pool:
                def occupy_nibi():
                    with remote.evaluation_slot():
                        started.set()
                        release.wait(2)
                started, release = threading.Event(), threading.Event()
                occupied = pool.submit(occupy_nibi)
                self.assertTrue(started.wait(1))
                pending = pool.submit(next_slot)
                try:
                    self.assertTrue(waiting.wait(1))
                    remote.close()
                    with self.assertRaises(VulcanEvaluationError):
                        pending.result(timeout=1)
                finally:
                    release.set()
                occupied.result(timeout=1)
        remote.close()
        vulcan.close.assert_called_once()
        nibi.close.assert_called_once()

    def test_notifications_emit_one_best_and_bind_both_clusters(self):
        remote, vulcan, nibi = self.remote(1, 1)
        remote.bind_run("run")
        remote.notify_step_best(2, {"best": 1.5}, 1.6)
        vulcan.bind_run.assert_called_once_with("run")
        nibi.bind_run.assert_called_once_with("run")
        vulcan.notify_step_best.assert_called_once()
        nibi.notify_step_best.assert_not_called()

    def test_config_resume_adds_nibi_without_changing_saved_policy_settings(self):
        validate_problem_config(self.cfg, source="configs/ac1.yaml")
        self.assertEqual(self.cfg["vulcan_job_ids"], [2734895])
        self.assertEqual(self.cfg["nibi_job_ids"], [29409241, 29409056, 29409057])
        load = next(node for node in ast.parse(Path("runtime/configuration.py").read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "load_config")
        overlay = next(node for node in load.body if isinstance(node, ast.For)
                       and isinstance(node.iter, ast.Tuple)
                       and any(isinstance(value, ast.Constant) and value.value == "nibi" for value in node.iter.elts))
        merged = {"vulcan": True, "vulcan_job_ids": [1], "advantage_mode": "hinge", "learning_rate": 0.00004}
        exec(compile(ast.Module(body=[overlay], type_ignores=[]), "runtime/configuration.py", "exec"),
             {"merged": merged, "ydict": self.cfg})
        self.assertTrue(merged["nibi"])
        self.assertTrue(merged["vulcan"])
        self.assertEqual(merged["vulcan_job_ids"], [2734895])
        self.assertEqual(merged["nibi_job_ids"], [29409241, 29409056, 29409057])
        self.assertEqual(merged["advantage_mode"], "hinge")
        self.assertEqual(merged["learning_rate"], 0.00004)
        invalid = {**self.cfg, "vulcan": False}
        with self.assertRaisesRegex(ValueError, "remote-only"):
            validate_problem_config(invalid)


if __name__ == "__main__":
    unittest.main()
