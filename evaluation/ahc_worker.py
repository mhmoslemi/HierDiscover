"""Dedicated env_cpp worker; one Ray pool, independently owned candidate jobs."""

import argparse
import json
import math
import os
from pathlib import Path
import socketserver
import subprocess
import sys
import tempfile
import threading
import uuid
from contextlib import ExitStack

from evaluation.ahc_assets import ROOT, cache_directory, require_environment
from evaluation.ahc_processes import stop_owned_processes
from evaluation.sandbox import initialize_worker_cpu_affinity
from evaluation.shared_service import receive, send


def evaluate_file(request_path, result_path, address):
    import ray

    request = json.loads(Path(request_path).read_text())
    # Every candidate is a separate Ray job. Disconnecting its driver reaps
    # unfinished tasks left by upstream early stopping, without stopping peers.
    runtime_environment = {
        "TTT_AHC_JOB_TOKEN": os.environ["TTT_AHC_JOB_TOKEN"],
        "TTT_AHC_OWNER": os.environ["TTT_AHC_OWNER"],
        "ALE_BENCH_CACHE": str(cache_directory()), "CUDA_VISIBLE_DEVICES": "",
    }
    if os.environ.get("TTT_CPU_BROKER_SOCKET"):
        runtime_environment.update(TTT_CPU_BROKER_SOCKET=os.environ["TTT_CPU_BROKER_SOCKET"],
                                   TTT_SHARED_JOB_TOKEN=os.environ["TTT_SHARED_JOB_TOKEN"])
    ray.init(address=address, log_to_driver=False, runtime_env={"env_vars": runtime_environment})
    try:
        if os.environ.get("TTT_CPU_BROKER_SOCKET"):
            from evaluation.ahc_shared import install_shared_execution
            install_shared_execution()
        from examples.ahc.lib.eval_task import run_ale_bench_task
        raw = run_ale_bench_task(request["code"], problem_id=request["problem"], lite_version=False,
                                 log_dir=str(Path(request_path).parent),
                                 num_cpus_per_task=request.get("eval_cpus", 2),
                                 time_limit=request.get("budget_s", 2))
        if "case_results" in raw:
            raw["case_results"] = [case.model_dump(mode="json", exclude={"input_str", "output_str", "error_str"})
                                   for case in raw["case_results"]]
        Path(result_path).write_text(json.dumps(raw, allow_nan=False))
    finally:
        ray.shutdown()


def run_job(request, address, directory, identity):
    if request.get("problem") != identity["benchmark"]["problem"] or not isinstance(request.get("code"), str):
        raise ValueError("AHC request must match the preflighted problem and contain source text")
    timeout = request.get("timeout_s")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("AHC candidate watchdog must be finite and positive")
    token = request.get("shared_job_token") or uuid.uuid4().hex
    environment = os.environ.copy()
    environment["TTT_AHC_JOB_TOKEN"] = token
    if os.environ.get("TTT_CPU_BROKER_SOCKET"):
        if not request.get("shared_job_token") or request.get("eval_cpus") != 1:
            raise ValueError("Shared AHC work needs an admitted candidate token and eval_cpus=1")
        environment["TTT_SHARED_JOB_TOKEN"] = token
    with tempfile.TemporaryDirectory(prefix="candidate-", dir=directory) as temporary:
        request_path, result_path = Path(temporary, "request.json"), Path(temporary, "result.json")
        request_path.write_text(json.dumps(request))
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(
                [sys.executable, "-m", "evaluation.ahc_worker", "--evaluate", str(request_path),
                 str(result_path), "--address", address], cwd=ROOT, env=environment,
                stdout=subprocess.DEVNULL, stderr=errors, start_new_session=True)
            try:
                process.wait(timeout=timeout)
                if process.returncode or not result_path.is_file():
                    errors.seek(0, os.SEEK_END)
                    errors.seek(max(0, errors.tell() - 12000))
                    detail = errors.read().decode(errors="replace")
                    message = f"AHC evaluation driver failed (exit {process.returncode})\n{detail}"
                    print(message, file=sys.stderr, flush=True)
                    return {"error": message, "driver_failed": True}
                result = json.loads(result_path.read_text())
                result["identity"] = identity
                return {"result": result}
            except subprocess.TimeoutExpired:
                return {"error": f"AHC candidate exceeded its {timeout:g}s infrastructure watchdog", "timeout": True}
            finally:
                # Includes native descendants, which Ray task cancellation alone
                # does not reliably reap. Tokens are unique to this candidate.
                stop_owned_processes("TTT_AHC_JOB_TOKEN", token, process)


def _watch_parent(fd, owner):
    # The pipe closes on trainer exit or exec. Read the descriptor directly:
    # a daemon holding stdin's buffered-reader lock can abort Python shutdown.
    try:
        while os.read(fd, 4096):
            pass
    finally:
        try:
            stop_owned_processes("TTT_AHC_OWNER", owner)
        finally:
            os._exit(0)


def serve(settings):
    ids = set(settings["cpu_ids"])
    if len(ids) < settings.get("eval_cpus", 2):
        raise ValueError("AHC CPU pool is smaller than eval_cpus")
    # Match the other CPU evaluators: restore the launch-reserved CPUs, then
    # verify the OS accepted them. The inherited trainer mask may be narrower.
    initialize_worker_cpu_affinity(ids)
    threading.Thread(target=_watch_parent,
                     args=(sys.stdin.fileno(), os.environ["TTT_AHC_OWNER"]), daemon=True).start()
    os.environ["ALE_BENCH_CACHE"] = settings["cache"]
    if settings.get("cpu_broker_socket"):
        os.environ["TTT_CPU_BROKER_SOCKET"] = settings["cpu_broker_socket"]
    identity = require_environment(settings["problem"])
    directory = Path(settings["directory"])
    from evaluation.ahc_ray import ray_pool

    resources = ExitStack()
    address = resources.enter_context(ray_pool(len(ids), directory))
    slots = threading.BoundedSemaphore(settings["workers"])

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            try:
                self.request.settimeout(30)
                request = receive(self.request)
                with slots:
                    response = run_job(request, address, directory, identity)
            except Exception as error:
                response = {"error": f"{type(error).__name__}: {error}"}
            try:
                send(self.request, response)
            except OSError:
                pass

    class Server(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True

    try:
        with Server(str(directory / "worker.sock"), Handler) as server:
            os.chmod(directory / "worker.sock", 0o600)
            temporary = directory / "ready.tmp"
            temporary.write_text(json.dumps(identity))
            temporary.replace(directory / "ready.json")
            server.serve_forever()
    finally:
        resources.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", choices=("ahc039", "ahc058"))
    group.add_argument("--serve", type=Path)
    group.add_argument("--evaluate", nargs=2, metavar=("REQUEST", "RESULT"))
    parser.add_argument("--address")
    args = parser.parse_args()
    if args.check:
        print(json.dumps(require_environment(args.check)))
    elif args.serve:
        serve(json.loads(args.serve.read_text()))
    else:
        evaluate_file(*args.evaluate, args.address)


if __name__ == "__main__":
    main()
