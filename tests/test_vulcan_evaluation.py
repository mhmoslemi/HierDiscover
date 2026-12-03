"""Exercise recovery through real subprocess pipes, without SSH or Slurm."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, redirect_stderr
import ast
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import threading
import unittest
from unittest.mock import patch

from evaluation import vulcan
from evaluation import vulcan_alerts
from diagnostics.evaluation_progress import CpuEvaluationProgress


FAKE_SSH = r'''
import base64, json, os, pickle, sys, time
from pathlib import Path

trace = Path(os.environ["FAKE_VULCAN_TRACE"])
def history():
    return [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
def record(event):
    with trace.open("a") as output:
        output.write(json.dumps(event) + "\n")
connection = sum(event["event"] == "connect" for event in history()) + 1
record({"event": "connect", "connection": connection})
scenario = os.environ["FAKE_VULCAN_SCENARIO"]
if scenario == "initial_failure" and connection <= 2:
    print("temporary SSH authentication failure", file=sys.stderr)
    sys.exit(255)
config = json.loads(sys.stdin.readline())
print(json.dumps({"event": "ready", "slots": 2, "nodes": "fake-node"}), flush=True)
if scenario == "idle_disconnect" and connection == 1:
    time.sleep(0.05)
    os._exit(42)
received = 0
for line in sys.stdin:
    request = json.loads(line)
    received += 1
    record({"event": "request", "connection": connection,
            "code": request["code"], "timeout_s": request["timeout_s"]})
    if scenario == "disconnect" and connection == 1:
        if received == 2:
            os._exit(42)
        continue
    if request["code"] == "retry" and sum(
            event.get("code") == "retry" for event in history()) == 1:
        print(json.dumps({"event": "deadline", "id": request["id"],
                          "remaining": request["timeout_s"]}), flush=True)
        print(json.dumps({"event": "error", "id": request["id"],
                          "error": "[Errno 32] Broken pipe"}), flush=True)
        continue
    if request["code"] == "always_fail":
        print(json.dumps({"event": "error", "id": request["id"],
                          "error": "temporary worker failure"}), flush=True)
        continue
    result = ({"ok": False, "error": "Timeout after 12s", "stdout": ""}
              if request["code"] == "timeout" else
              {"ok": True, "value": request["code"], "stdout": ""})
    print(json.dumps({"event": "deadline", "id": request["id"],
                      "remaining": request["timeout_s"]}), flush=True)
    print(json.dumps({"event": "result", "id": request["id"],
                      "payload": base64.b64encode(pickle.dumps(result)).decode()}), flush=True)
'''


class VulcanRecoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        fake = root / "ssh.py"
        fake.write_text(FAKE_SSH)
        self.trace = root / "trace.jsonl"
        self.scenario = "normal"
        original_popen = subprocess.Popen

        def connect(command, **kwargs):
            return original_popen(
                [sys.executable, "-u", str(fake)],
                env=dict(os.environ, FAKE_VULCAN_TRACE=str(self.trace),
                         FAKE_VULCAN_SCENARIO=self.scenario), **kwargs)

        self.addCleanup(patch.stopall)
        patch.object(vulcan.subprocess, "Popen", side_effect=connect).start()
        patch.object(vulcan, "_RETRY_INITIAL_S", 0.01, create=True).start()
        patch.object(vulcan, "_RETRY_MAX_S", 0.02, create=True).start()
        patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "", "TELEGRAM_CHAT_ID": ""}).start()

    def evaluator(self):
        evaluator = vulcan.VulcanEvaluator({
            "vulcan_job_ids": [123], "vulcan_python": sys.executable,
            "sandbox_timeout_s": 12})
        self.addCleanup(evaluator.close)
        return evaluator

    def history(self):
        return [json.loads(line) for line in self.trace.read_text().splitlines()]

    def test_worker_failure_resubmits_without_poisoning_other_requests(self):
        evaluator = self.evaluator()
        with ThreadPoolExecutor(max_workers=2) as pool:
            failed_once = pool.submit(evaluator.run_code, "retry", "run", 12)
            other = pool.submit(evaluator.run_code, "other", "run", 12)
            self.assertEqual(other.result(timeout=5)["value"], "other")
            self.assertEqual(failed_once.result(timeout=5)["value"], "retry")
        requests = [event for event in self.history() if event["event"] == "request"]
        self.assertEqual([event["code"] for event in requests].count("retry"), 2)
        self.assertEqual([event["code"] for event in requests].count("other"), 1)
        self.assertTrue(all(event["timeout_s"] == 12 for event in requests))
        self.assertEqual(sum(event["event"] == "connect" for event in self.history()), 1)

    def test_disconnect_reconnects_once_and_replays_pending_requests(self):
        self.scenario = "disconnect"
        evaluator = self.evaluator()
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(evaluator.run_code, code, "run", 12)
                       for code in ("first", "second")]
            self.assertEqual([future.result(timeout=5)["value"] for future in futures],
                             ["first", "second"])
        self.assertEqual(sum(event["event"] == "connect" for event in self.history()), 2)

    def test_initial_connection_failure_recovers(self):
        self.scenario = "initial_failure"
        evaluator = self.evaluator()
        self.assertEqual(evaluator.run_code("ready", "run", 12)["value"], "ready")
        self.assertEqual(sum(event["event"] == "connect" for event in self.history()), 3)

    def test_many_pending_requests_share_one_reconnection(self):
        self.scenario = "disconnect"
        evaluator = self.evaluator()
        codes = [f"candidate-{index}" for index in range(20)]
        with ThreadPoolExecutor(max_workers=20) as pool:
            futures = [pool.submit(evaluator.run_code, code, "run", 12) for code in codes]
            self.assertEqual([future.result(timeout=5)["value"] for future in futures], codes)
        self.assertEqual(sum(event["event"] == "connect" for event in self.history()), 2)

    def test_program_timeout_is_returned_without_retry(self):
        evaluator = self.evaluator()
        self.assertFalse(evaluator.run_code("timeout", "run", 12)["ok"])
        self.assertEqual(sum(event["event"] == "request" for event in self.history()), 1)

    def test_close_interrupts_retry_wait(self):
        evaluator = self.evaluator()
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(evaluator.run_code, "always_fail", "run", 12)
            limit = time.monotonic() + 3
            while not any(event.get("code") == "always_fail" for event in self.history()):
                self.assertLess(time.monotonic(), limit)
                time.sleep(0.01)
            evaluator.close()
            with self.assertRaises(vulcan.VulcanEvaluationError):
                future.result(timeout=3)

    def test_retry_does_not_make_progress_queue_negative(self):
        evaluator = self.evaluator()
        lines = []
        progress = CpuEvaluationProgress(0, 1, interval=0.005)
        with patch("diagnostics.evaluation_progress.write_progress_line", side_effect=lines.append):
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = progress.submit(pool, evaluator.run_code, "retry", "run", 12)
                    self.assertTrue(future.result(timeout=5)["ok"])
            finally:
                progress.close()
        self.assertTrue(lines)
        self.assertIn("1/1 done", lines[-1])
        self.assertIn("0 running, 0 queued", lines[-1])
        self.assertFalse(any("-1 queued" in line for line in lines))

    def test_telegram_alerts_are_throttled_and_do_not_block_evaluation(self):
        entered, release = threading.Event(), threading.Event()
        def slow_send(*_args, **_kwargs):
            entered.set()
            release.wait(timeout=3)
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "test-secret", "TELEGRAM_CHAT_ID": "1"}), \
                patch.object(vulcan_alerts, "_send", side_effect=slow_send) as send:
            evaluator = self.evaluator()
            try:
                evaluator._alerts.report("connection", "one")
                self.assertTrue(entered.wait(timeout=1))
                evaluator._alerts.report("connection", "two")
                self.assertEqual(evaluator.run_code("unblocked", "run", 12)["value"], "unblocked")
            finally:
                release.set()
                evaluator.close()
            self.assertEqual(send.call_count, 1)

    def test_telegram_delivery_failure_does_not_leak_token(self):
        output = io.StringIO()
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "test-secret", "TELEGRAM_CHAT_ID": "1"}), \
                patch.object(vulcan_alerts, "_send", side_effect=OSError("URL with test-secret")), \
                redirect_stderr(output):
            alerts = vulcan_alerts.VulcanAlerts("fake", [123])
            alerts.report("connection", "Connection failed")
            alerts.close()
        self.assertIn("Telegram alert delivery failed", output.getvalue())
        self.assertNotIn("test-secret", output.getvalue())

    def test_step_bests_are_green_silent_and_not_throttled(self):
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "test-secret", "TELEGRAM_CHAT_ID": "1"}), \
                patch.object(vulcan_alerts, "_send") as send:
            evaluator = self.evaluator()
            evaluator.bind_run("/runs/ac1-hinge-example")
            def stats(value, maximize=False):
                return {"best_seen_raw_score": value, "result_maximize": maximize,
                        "result_metric_name": "upper bound"}
            evaluator.notify_step_best(0, stats(1.8), 2.0)
            evaluator.notify_step_best(1, stats(1.8), 1.8)
            evaluator.notify_step_best(2, stats(1.9), 1.8)
            evaluator.notify_step_best(3, stats(float("nan")), 1.8)
            evaluator.notify_step_best(4, stats(None), 1.8)
            evaluator.notify_step_best(5, stats(1.7), 1.8)
            evaluator.notify_step_best(6, stats(3.0, maximize=True), 2.0)
            evaluator.close()
        self.assertEqual(send.call_count, 3)
        messages = [call.args[2] for call in send.call_args_list]
        self.assertTrue(all(message.startswith("🟢") for message in messages))
        self.assertTrue(all(call.kwargs["silent"] for call in send.call_args_list))
        self.assertIn("ac1-hinge-example", messages[0])
        self.assertIn("Step 0 completed", messages[0])
        self.assertIn("upper bound: 1.800000000", messages[0])
        self.assertIn("1.700000000", messages[1])

    def test_error_alerts_are_red_audible_and_deduplicate_identical_errors(self):
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "test-secret", "TELEGRAM_CHAT_ID": "1"}), \
                patch.object(vulcan_alerts, "_send") as send:
            alerts = vulcan_alerts.VulcanAlerts("Vulcan", [123])
            alerts.report("connection", "SSH failure, attempt 1", error_key="connection refused")
            alerts.report("connection", "SSH failure, attempt 2", error_key="connection refused")
            alerts.report("connection", "SSH authentication failure", error_key="permission denied")
            alerts.report("worker", "Slurm launch failed", error_key="broken pipe")
            alerts.report("connection_recovered", "SSH recovered")
            alerts.close()
        self.assertEqual(send.call_count, 4)
        for call in send.call_args_list[:3]:
            self.assertTrue(call.args[2].startswith("🔴"))
            self.assertFalse(call.kwargs["silent"])
        self.assertTrue(send.call_args_list[3].args[2].startswith("🔵"))
        self.assertTrue(send.call_args_list[3].kwargs["silent"])

    def test_idle_ssh_disconnect_also_sends_red_notification(self):
        self.scenario = "idle_disconnect"
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "test-secret", "TELEGRAM_CHAT_ID": "1"}), \
                patch.object(vulcan_alerts, "_send") as send:
            evaluator = self.evaluator()
            limit = time.monotonic() + 3
            while evaluator._session.healthy:
                self.assertLess(time.monotonic(), limit)
                time.sleep(0.01)
            self.assertEqual(evaluator.run_code("after idle disconnect", "run", 12)["value"],
                             "after idle disconnect")
            evaluator.close()
        errors = [call for call in send.call_args_list if call.args[2].startswith("🔴")]
        self.assertTrue(errors)
        self.assertTrue(all(not call.kwargs["silent"] for call in errors))

    def test_fatal_run_error_notifies_after_evaluator_cleanup(self):
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "test-secret", "TELEGRAM_CHAT_ID": "1"}), \
                patch.object(vulcan_alerts, "_send") as send:
            evaluator = self.evaluator()
            evaluator.bind_run("/runs/erdos-example")
            evaluator.close()
            error = RuntimeError("training failed")
            self.assertFalse(evaluator.notify_error_on_exit(type(error), error, None))
            evaluator.notify_error_on_exit(None, None, None)
            evaluator.notify_error_on_exit(KeyboardInterrupt, KeyboardInterrupt(), None)
        send.assert_called_once()
        self.assertIn("🔴", send.call_args.args[2])
        self.assertIn("erdos-example", send.call_args.args[2])
        self.assertIn("training failed", send.call_args.args[2])
        self.assertFalse(send.call_args.kwargs["silent"])

    def test_telegram_api_receives_the_silent_flag(self):
        from unittest.mock import MagicMock
        response = MagicMock()
        response.__enter__.side_effect = lambda: io.StringIO('{"ok":true}')
        with patch.object(vulcan_alerts.urllib.request, "urlopen", return_value=response) as open_url:
            vulcan_alerts._send("fake-token", "123", "🟢 best", silent=True)
            vulcan_alerts._send("fake-token", "123", "🔴 error", silent=False)
        payloads = [json.loads(call.args[0].data) for call in open_url.call_args_list]
        self.assertTrue(payloads[0]["disable_notification"])
        self.assertFalse(payloads[1]["disable_notification"])

    def test_run_alerts_survive_trainer_startup_cleanup(self):
        source = Path(vulcan.__file__).resolve().parents[1] / "orchestrator.py"
        main = next(node for node in ast.parse(source.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "main")
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "test-secret", "TELEGRAM_CHAT_ID": "1"}), \
                patch.object(vulcan_alerts, "_send") as send:
            evaluator = self.evaluator()
            def run(startup, notifications):
                notifications.push(evaluator.notify_error_on_exit)
                startup.close()
                self.assertEqual(evaluator.run_code("after startup", "run", 12)["value"],
                                 "after startup")
                raise RuntimeError("later run failure")
            namespace = {"ExitStack": ExitStack, "_main": run}
            exec(compile(ast.Module(body=[main], type_ignores=[]), str(source), "exec"), namespace)
            with self.assertRaisesRegex(RuntimeError, "later run failure"):
                namespace["main"]()
        send.assert_called_once()
        self.assertIn("later run failure", send.call_args.args[2])
        self.assertFalse(send.call_args.kwargs["silent"])


class VulcanBrokerTests(unittest.TestCase):
    def test_broken_pipe_retains_slurm_stderr(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scontrol = root / "scontrol"
            scontrol.write_text(
                f"#!{sys.executable}\nimport os\n"
                "print(f'JobState=RUNNING UserId=test({os.getuid()}) NumCPUs=2 NodeList=fake')\n")
            scontrol.chmod(0o700)
            srun = root / "srun"
            srun.write_text(
                f"#!{sys.executable}\nimport sys\n"
                "print('specific Slurm launch failure',file=sys.stderr,flush=True)\n"
                "sys.exit(7)\n")
            srun.chmod(0o700)
            python = root / "python"
            python.write_text(f"#!{sys.executable}\nprint('probe OK')\n")
            python.chmod(0o700)
            source = Path(vulcan.__file__).with_name("vulcan_worker.py").read_text()
            config = {"job_ids": [123], "python": str(python),
                      "worker_source": source, "sandbox_source": "pass"}
            request = {"id": 1, "code": "x" * 1_000_000,
                       "entrypoint": "run", "timeout_s": 12}
            process = subprocess.Popen(
                [sys.executable, "-u", "-c", source],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, env=dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"]))
            try:
                process.stdin.write(json.dumps(config) + "\n")
                process.stdin.flush()
                self.assertEqual(json.loads(process.stdout.readline())["event"], "ready")
                process.stdin.write(json.dumps(request) + "\n")
                process.stdin.flush()
                event = json.loads(process.stdout.readline())
                self.assertEqual(event["event"], "error")
                self.assertIn("Broken pipe", event["error"])
                self.assertIn("specific Slurm launch failure", event["error"])
                self.assertIn("123", event["error"])
            finally:
                process.stdin.close()
                process.wait(timeout=5)
                process.stdout.close()
                process.stderr.close()


if __name__ == "__main__":
    unittest.main()
