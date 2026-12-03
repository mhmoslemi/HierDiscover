"""Local-only routing, timeout retry, configuration and sandbox checks."""

import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from config_validation import validate_problem_config
from diagnostics.evaluation_progress import CpuEvaluationProgress
from evaluation.hybrid_cpu import HybridCpuPool
from evaluation.vulcan import VulcanEvaluator
from problems.ac_inequalities import ACInequalities
from problems.base import Problem, ParentContext, RewardResult
from problems.erdos import ErdosMinOverlap


def result(value=1, *, failure=""):
    return RewardResult(reward=value, valid=not failure, failure_kind=failure)


class RoutingTests(unittest.TestCase):
    def pool(self, total, *, local=1, remote=2, tail=30, retry_timeouts=True):
        pool = HybridCpuPool(ThreadPoolExecutor(local), ThreadPoolExecutor(remote),
                             local_workers=local, remote_workers=remote,
                             rollout_count=total, remote_tail=tail,
                             retry_local_timeouts=retry_timeouts)
        self.addCleanup(pool.shutdown)
        return pool

    def test_local_timeout_retries_nibi_without_holding_local_worker(self):
        pool = self.pool(2, tail=0, remote=1)
        remote_started, release = threading.Event(), threading.Event()
        calls = []
        self.addCleanup(release.set)

        def evaluate(index, *, evaluation_site):
            calls.append((index, evaluation_site))
            if index == 0 and evaluation_site == "local":
                return result(failure="timeout")
            if index == 0:
                remote_started.set()
                release.wait(2)
                return result(9)
            return result(4)

        retry = pool.submit(evaluate, 0)
        self.assertTrue(remote_started.wait(1))
        self.assertFalse(retry.done())
        other = pool.submit(evaluate, 1)
        self.assertEqual(other.result(timeout=1).evaluation_site, "local")
        release.set()
        final = retry.result(timeout=1)
        self.assertEqual(final.reward, 9)
        self.assertEqual(final.evaluation_site, "nibi")
        self.assertTrue(final.local_timeout_retry)
        self.assertEqual(calls.count((0, "local")), 1)
        self.assertEqual(calls.count((0, "nibi")), 1)

    def test_disabled_retries_leave_timeouts_final_on_either_site(self):
        pool = self.pool(2, tail=1, retry_timeouts=False)
        calls = []

        def evaluate(index, *, evaluation_site):
            calls.append((index, evaluation_site))
            return result(0, failure="timeout")

        local = pool.submit(evaluate, 0).result(timeout=1)
        remote = pool.submit(evaluate, 1).result(timeout=1)
        self.assertEqual(calls, [(0, "local"), (1, "nibi")])
        for value, site in ((local, "local"), (remote, "nibi")):
            self.assertEqual(value.reward, 0)
            self.assertEqual(value.failure_kind, "timeout")
            self.assertEqual(value.evaluation_site, site)
            self.assertFalse(value.local_timeout_retry)

    def test_final_thirty_submissions_go_only_to_nibi(self):
        pool = self.pool(36)
        def evaluate(index, *, evaluation_site):return result(index)
        values = [pool.submit(evaluate, index).result(timeout=1) for index in range(36)]
        self.assertTrue(all(value.evaluation_site == "local" for value in values[:6]))
        self.assertTrue(all(value.evaluation_site == "nibi" for value in values[6:]))

    def test_malformed_positions_do_not_shift_tail_routing(self):
        pool = self.pool(32)
        pool.skip()
        def evaluate(*, evaluation_site):return result()
        self.assertEqual(pool.submit(evaluate).result(timeout=1).evaluation_site, "local")
        for _ in range(30):
            self.assertEqual(pool.submit(evaluate).result(timeout=1).evaluation_site, "nibi")

    def test_small_batch_all_uses_nibi(self):
        pool = self.pool(2)
        def evaluate(*, evaluation_site):return result()
        self.assertEqual(pool.submit(evaluate).result(timeout=1).evaluation_site, "nibi")
        self.assertEqual(pool.submit(evaluate).result(timeout=1).evaluation_site, "nibi")

    def test_remote_works_while_local_is_busy(self):
        pool = self.pool(3, tail=0, remote=1)
        local_started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        def evaluate(index, *, evaluation_site):
            if index == 0:
                local_started.set()
                release.wait(2)
            return result(index)
        first = pool.submit(evaluate, 0)
        self.assertTrue(local_started.wait(1))
        second = pool.submit(evaluate, 1)
        self.assertEqual(second.result(timeout=1).evaluation_site, "nibi")
        release.set()
        self.assertTrue(first.result(timeout=1).valid)

    def test_code_errors_do_not_retry_and_nibi_timeout_is_terminal(self):
        pool = self.pool(3, tail=0)
        calls = []
        def evaluate(index, *, evaluation_site):
            calls.append((index, evaluation_site))
            return result(failure="code" if index == 0 else "timeout")
        code = pool.submit(evaluate, 0).result(timeout=1)
        timeout = pool.submit(evaluate, 1).result(timeout=1)
        self.assertEqual(code.failure_kind, "code")
        self.assertEqual(timeout.failure_kind, "timeout")
        self.assertEqual(timeout.evaluation_site, "nibi")
        self.assertEqual([call for call in calls if call[0] == 0], [(0, "local")])
        self.assertEqual([call for call in calls if call[0] == 1], [(1, "local"), (1, "nibi")])

    def test_infrastructure_errors_propagate_without_fabricating_rewards(self):
        pool = self.pool(1)
        def evaluate(*, evaluation_site):raise RuntimeError("remote unavailable")
        with self.assertRaisesRegex(RuntimeError, "remote unavailable"):
            pool.submit(evaluate).result(timeout=1)

    def test_callbacks_can_submit_more_work_without_deadlock(self):
        pool = self.pool(2, tail=0)
        observed = []
        def evaluate(*, evaluation_site):return result()
        first = pool.submit(evaluate)
        first.add_done_callback(lambda _: observed.append(pool.submit(evaluate)))
        first.result(timeout=1)
        limit = time.monotonic() + 1
        while not observed:
            self.assertLess(time.monotonic(), limit)
            time.sleep(0.001)
        self.assertTrue(observed[0].result(timeout=1).valid)

    def test_large_batch_respects_both_capacities_and_drains_retries_on_shutdown(self):
        pool = self.pool(240, local=3, remote=5)
        lock = threading.Lock()
        active, maximum, calls = Counter(), Counter(), Counter()

        def evaluate(index, *, evaluation_site):
            with lock:
                calls[index, evaluation_site] += 1
                active[evaluation_site] += 1
                maximum[evaluation_site] = max(maximum[evaluation_site], active[evaluation_site])
            time.sleep(0.001)
            with lock:
                active[evaluation_site] -= 1
            return (result(failure="timeout") if evaluation_site == "local" and index % 7 == 0
                    else result(index))

        futures = [pool.submit(evaluate, index) for index in range(240)]
        pool.shutdown(wait=True)
        values = [future.result(timeout=1) for future in futures]
        self.assertEqual([value.reward for value in values], list(range(240)))
        self.assertTrue(all(value.evaluation_site == "nibi" for value in values[-30:]))
        self.assertEqual(maximum["local"], 3)
        self.assertEqual(maximum["nibi"], 5)
        self.assertFalse(any(count > 1 for count in calls.values()))
        self.assertGreater(sum(value.local_timeout_retry for value in values), 0)

    def test_timeout_retry_counts_as_one_completed_evaluation(self):
        pool = self.pool(1, tail=0)
        progress = CpuEvaluationProgress(0, 1, interval=0.005)
        lines = []

        def evaluate(*, evaluation_site, on_sandbox_deadline):
            on_sandbox_deadline(time.monotonic() + 30)
            on_sandbox_deadline(None)
            return result(failure="timeout") if evaluation_site == "local" else result(7)

        with patch("diagnostics.evaluation_progress.write_progress_line", side_effect=lines.append):
            try:
                self.assertEqual(progress.submit(pool, evaluate).result(timeout=2).reward, 7)
                pool.shutdown()
            finally:
                progress.close()
        self.assertIn("1/1 done", lines[-1])
        self.assertIn("0 running, 0 queued", lines[-1])
        self.assertFalse(any("-1 queued" in line for line in lines))


class ToyProblem(Problem):
    def build_prompt(self, parent):return [{"role": "user", "content": "unchanged prompt"}]
    def preprocess(self, code, parent):return code + "\n# same parent " + parent.code
    def score(self, output, stdout):return RewardResult(reward=float(output), valid=True, stdout=stdout)
    def seed_states(self):return []


class ConfigurationAndSandboxTests(unittest.TestCase):
    def config(self):return yaml.safe_load(Path("configs/ac2.yaml").read_text())

    def test_ac2_config_has_requested_jobs_and_preserves_local_settings(self):
        cfg = self.config()
        validate_problem_config(cfg, source="configs/ac2.yaml")
        self.assertTrue(cfg["nibi"])
        self.assertFalse(cfg["vulcan"])
        self.assertEqual(cfg["nibi_job_ids"], [29403095, 29403362])
        self.assertEqual(cfg["nibi_python"], "/home/mmoslem3/scratch/unsloth_env/bin/python")
        self.assertEqual(cfg["nibi_tail_evals"], 0)
        self.assertFalse(cfg["nibi_retry_local_timeouts"])
        self.assertEqual(cfg["budget_s"], 1900)
        self.assertEqual(cfg["sandbox_timeout_s"], 2000)
        self.assertEqual(cfg["eval_cpus"], 2)
        self.assertEqual(cfg["reward_workers"], 1)
        self.assertTrue(cfg["isolate_eval"])
        self.assertFalse(cfg["cpu_pool_eval"])

    def test_invalid_remote_configuration_is_rejected(self):
        for key, value in (("nibi", "true"), ("nibi_job_ids", [1, 1]),
                           ("nibi_job_ids", []), ("nibi_tail_evals", -1), ("nibi_python", ""),
                           ("nibi_retry_local_timeouts", "false"), ("nibi_retry_local_timeouts", 0)):
            with self.subTest(key=key, value=value):
                cfg = self.config();cfg[key] = value
                with self.assertRaises(ValueError):validate_problem_config(cfg)
        cfg = self.config();cfg["vulcan"] = True
        with self.assertRaises(ValueError):validate_problem_config(cfg)

    def test_resume_replaces_saved_remote_settings_with_launch_yaml(self):
        tree = ast.parse(Path("runtime/configuration.py").read_text())
        load = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "load_config")
        overlay = next(node for node in load.body if isinstance(node, ast.For)
                       and isinstance(node.iter, ast.Tuple)
                       and any(isinstance(value, ast.Constant) and value.value == "nibi"
                               for value in node.iter.elts))
        code = compile(ast.Module(body=[overlay], type_ignores=[]), "runtime/configuration.py", "exec")
        saved = {"nibi": False, "nibi_job_ids": [1], "nibi_host": "old-host",
                 "vulcan": True, "nibi_retry_local_timeouts": True,
                 "reward_scale": 7, "advantage_mode": "hinge"}
        merged = dict(saved)
        exec(code, {"merged": merged, "ydict": self.config()})
        self.assertTrue(merged["nibi"])
        self.assertFalse(merged["vulcan"])
        self.assertEqual(merged["nibi_job_ids"], [29403095, 29403362])
        self.assertFalse(merged["nibi_retry_local_timeouts"])
        self.assertEqual(merged["reward_scale"], saved["reward_scale"])
        self.assertEqual(merged["advantage_mode"], saved["advantage_mode"])
        exec(code, {"merged": merged, "ydict": {"nibi": False}})
        self.assertFalse(merged["nibi"])
        self.assertNotIn("nibi_job_ids", merged)
        self.assertNotIn("vulcan", merged)
        merged["nibi_retry_local_timeouts"] = True
        erdos = yaml.safe_load(Path("configs/erdos.yaml").read_text())
        exec(code, {"merged": merged, "ydict": erdos})
        self.assertEqual(merged["nibi_job_ids"], erdos["nibi_job_ids"])
        self.assertFalse(merged["nibi_retry_local_timeouts"])
        exec(code, {"merged": merged, "ydict": self.config()})
        self.assertFalse(merged["nibi_retry_local_timeouts"])
        self.assertEqual(merged["nibi_tail_evals"], 0)

    def test_nibi_factory_uses_nibi_not_vulcan_endpoint_without_connecting(self):
        cfg = self.config()
        with patch.object(VulcanEvaluator, "_get_session"), \
                patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "", "TELEGRAM_CHAT_ID": ""}):
            remote = VulcanEvaluator.for_nibi(cfg)
            try:
                self.assertEqual(remote.host, "Nibi")
                self.assertEqual(remote.job_ids, [29403095, 29403362])
                self.assertEqual(remote.cluster_name, "Nibi")
                self.assertEqual(remote._cfg["vulcan_python"], cfg["nibi_python"])
            finally:remote.close()

    def test_local_and_remote_use_identical_preprocessed_program_and_score(self):
        problem = ToyProblem({"eval_cpus": 1, "budget_s": 1900, "sandbox_timeout_s": 2000})
        parent = ParentContext(code="parent")
        seen = []
        def sandbox(code, **options):
            seen.append((code, options))
            return {"ok": True, "value": 7, "stdout": "same output"}
        text = "```python\ndef run(): return 7\n```"
        with patch("problems.base.run_code", side_effect=sandbox):
            local = problem.compute_reward(text, parent, 2000)
        remote = problem.compute_reward(text, parent, 2000, sandbox_runner=sandbox)
        self.assertEqual(local.reward, remote.reward)
        self.assertEqual(local.stdout, remote.stdout)
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[0][1]["timeout_s"], 2000)
        self.assertEqual(problem.build_prompt(parent), [{"role": "user", "content": "unchanged prompt"}])

    def test_actual_ac2_prompt_preprocessing_and_scoring_match_across_sites(self):
        cfg = self.config()
        baseline = ACInequalities({**cfg, "nibi": False})
        remote = SimpleNamespace(run_code=lambda *args, **kwargs: {
            "ok": True, "value": [1.0, 2.0, 1.0], "stdout": ""})
        with patch.object(VulcanEvaluator, "for_nibi", return_value=remote):
            hybrid = ACInequalities(cfg)
        parent = ParentContext(code="parent", construction=[1.0, 2.0, 1.0], raw_score=0.8)
        code = "def construct_function(): return [1.0, 2.0, 1.0]"
        self.assertEqual(baseline.build_prompt(parent), hybrid.build_prompt(parent))
        self.assertEqual(baseline.preprocess(code, parent), hybrid.preprocess(code, parent))
        with patch("problems.base.run_code", side_effect=remote.run_code):
            local_result = baseline.compute_reward("```python\n" + code + "\n```", parent, 2000)
        remote_result = hybrid.compute_reward("```python\n" + code + "\n```", parent, 2000,
                                              sandbox_runner=remote.run_code)
        self.assertTrue(local_result.valid)
        self.assertEqual(local_result, remote_result)

    def test_evaluation_pool_keeps_existing_local_pool_and_routes_remote_explicitly(self):
        tree = ast.parse(Path("orchestrator.py").read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "_evaluation_pool")
        local_calls, remote_calls = [], []
        local_pool = ThreadPoolExecutor(1)
        def local_evaluate(text, parent, **options):
            local_calls.append((text, parent, options));return result(4)
        remote = SimpleNamespace(capacity=2, run_code=object())
        def compute_reward(text, parent, timeout, **options):
            remote_calls.append((text, parent, timeout, options));return result(9)
        namespace = {"_standard_evaluation_pool": lambda *args, **kwargs:
                     (local_pool, local_evaluate, {"evaluation_workers": 1}),
                     "setting_log_only": lambda *args, **kwargs: None}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "orchestrator.py", "exec"), namespace)
        cfg = SimpleNamespace(nibi=True, nibi_tail_evals=1, sandbox_timeout_s=2000)
        pool, evaluate, _ = namespace["_evaluation_pool"](
            cfg, SimpleNamespace(nibi_evaluator=remote, compute_reward=compute_reward), 2, 0, None)
        parent = object()
        try:
            self.assertEqual(pool.submit(evaluate, "first", parent).result(timeout=1).reward, 4)
            self.assertEqual(pool.submit(evaluate, "tail", parent).result(timeout=1).reward, 9)
        finally:pool.shutdown()
        self.assertEqual(local_calls[0][:2], ("first", parent))
        self.assertEqual(remote_calls[0][:3], ("tail", parent, 2000))
        self.assertIs(remote_calls[0][3]["sandbox_runner"], remote.run_code)

    def test_ac2_all_submissions_prefer_local_and_nibi_only_takes_overflow(self):
        function = next(node for node in ast.parse(Path("orchestrator.py").read_text()).body
                        if isinstance(node, ast.FunctionDef) and node.name == "_evaluation_pool")
        started, release = threading.Event(), threading.Event()
        local_pool = ThreadPoolExecutor(1)
        remote_calls = []

        def local_evaluate(text, parent, **options):
            if text == "busy":
                started.set()
                release.wait(2)
            return result(0, failure="timeout")

        def remote_evaluate(text, parent, timeout, **options):
            remote_calls.append(text)
            return result(9)

        namespace = {"_standard_evaluation_pool": lambda *args, **kwargs:
                     (local_pool, local_evaluate, {"evaluation_workers": 1}),
                     "setting_log_only": lambda *args, **kwargs: None}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "orchestrator.py", "exec"), namespace)
        pool, evaluate, _ = namespace["_evaluation_pool"](
            SimpleNamespace(**self.config()), SimpleNamespace(
                nibi_evaluator=SimpleNamespace(capacity=50, run_code=object()),
                compute_reward=remote_evaluate), 33, 0, None)
        try:
            for index in range(31):
                value = pool.submit(evaluate, str(index), None).result(timeout=1)
                self.assertEqual(value.evaluation_site, "local")
                self.assertEqual(value.failure_kind, "timeout")
            self.assertEqual(remote_calls, [])
            busy = pool.submit(evaluate, "busy", None)
            self.assertTrue(started.wait(1))
            overflow = pool.submit(evaluate, "overflow", None).result(timeout=1)
            self.assertEqual(overflow.evaluation_site, "nibi")
            self.assertEqual(remote_calls, ["overflow"])
            release.set()
            self.assertEqual(busy.result(timeout=1).evaluation_site, "local")
        finally:
            release.set()
            pool.shutdown()

    def test_erdos_launch_keeps_local_timeout_and_routes_final_thirty_to_nibi(self):
        config = yaml.safe_load(Path("configs/erdos.yaml").read_text())
        validate_problem_config(config, source="configs/erdos.yaml")
        tree = ast.parse(Path("orchestrator.py").read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "_evaluation_pool")
        local_pool = ThreadPoolExecutor(1)
        local_calls, remote_calls = [], []

        def local_evaluate(text, parent, **options):
            local_calls.append(text)
            return result(0, failure="timeout")

        def compute_reward(text, parent, timeout, **options):
            remote_calls.append((text, timeout))
            return result(9)

        namespace = {"_standard_evaluation_pool": lambda *args, **kwargs:
                     (local_pool, local_evaluate, {"evaluation_workers": 1}),
                     "setting_log_only": lambda *args, **kwargs: None}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "orchestrator.py", "exec"), namespace)
        pool, evaluate, stats = namespace["_evaluation_pool"](
            SimpleNamespace(**config), SimpleNamespace(
                nibi_evaluator=SimpleNamespace(capacity=50, run_code=object()),
                compute_reward=compute_reward), 31, 0, None)
        try:
            local = pool.submit(evaluate, "local", object()).result(timeout=1)
            self.assertEqual(local.failure_kind, "timeout")
            self.assertEqual(local.reward, 0)
            self.assertFalse(local.local_timeout_retry)
            tail = [pool.submit(evaluate, str(index), object()) for index in range(30)]
            self.assertTrue(all(future.result(timeout=1).evaluation_site == "nibi" for future in tail))
        finally:
            pool.shutdown()
        self.assertEqual(local_calls, ["local"])
        self.assertEqual(len(remote_calls), 30)
        self.assertTrue(all(timeout == config["sandbox_timeout_s"] for _, timeout in remote_calls))
        self.assertEqual(stats["evaluation_local_workers"], 1)
        self.assertEqual(stats["evaluation_remote_workers"], 31)

    def test_actual_erdos_prompt_preprocessing_and_scoring_match_across_sites(self):
        config = yaml.safe_load(Path("configs/erdos.yaml").read_text())
        baseline = ErdosMinOverlap({**config, "nibi": False})
        remote = SimpleNamespace(run_code=lambda *args, **kwargs: {
            "ok": True, "value": ([0.5] * 4, 0.5, 4), "stdout": ""})
        with patch.object(VulcanEvaluator, "for_nibi", return_value=remote):
            hybrid = ErdosMinOverlap(config)
        parent = ParentContext(code="parent", construction=[0.5] * 4, raw_score=0.5)
        code = "def run(): return [0.5] * 4, 0.5, 4"
        self.assertEqual(baseline.build_prompt(parent), hybrid.build_prompt(parent))
        self.assertEqual(baseline.preprocess(code, parent), hybrid.preprocess(code, parent))
        text = "```python\n" + code + "\n```"
        with patch("problems.base.run_code", side_effect=remote.run_code):
            local_result = baseline.compute_reward(text, parent, 2000)
        remote_result = hybrid.compute_reward(text, parent, 2000, sandbox_runner=remote.run_code)
        self.assertTrue(local_result.valid)
        self.assertEqual(local_result, remote_result)

    def test_disabling_nibi_returns_original_local_executor_and_evaluate(self):
        tree = ast.parse(Path("orchestrator.py").read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "_evaluation_pool")
        original = (object(), object(), {"evaluation_workers": 4})
        namespace = {"_standard_evaluation_pool": lambda *args, **kwargs: original}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "orchestrator.py", "exec"), namespace)
        actual = namespace["_evaluation_pool"](SimpleNamespace(nibi=False), object(), 100, 0, None)
        self.assertTrue(all(a is b for a, b in zip(actual, original)))


if __name__ == "__main__":unittest.main()
