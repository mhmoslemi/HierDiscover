"""Stdlib-only SSH broker and Slurm task, shipped without a remote checkout."""

import base64
import concurrent.futures
import json
import os
import pickle
from queue import Queue
import re
import signal
import subprocess
import sys
import threading
import time


def emit(message):
    print(json.dumps(message), flush=True)


def compute():
    request = json.loads(sys.stdin.readline())
    namespace = {"__name__": "vulcan_sandbox"}
    exec(compile(request.pop("sandbox_source"), "sandbox.py", "exec"), namespace)

    def deadline(value):
        emit({"event": "deadline", "remaining": (
            None if value is None else max(0, value - time.monotonic()))})

    try:
        if len(os.sched_getaffinity(0)) != 2:
            raise RuntimeError("Slurm did not bind this evaluation to two CPUs")
        result = namespace["run_code"](
            **request, max_cpus=2, cpu_id=None,
            on_sandbox_deadline=deadline)
        emit({"event": "result", "payload": base64.b64encode(
            pickle.dumps(result, protocol=4)).decode("ascii")})
    except Exception as error:
        emit({"event": "error", "error": str(error)})


def stop_step(process):
    if process.poll() is not None:
        return
    try:
        # srun handles SIGINT by cancelling its own step, never the allocation.
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
    except ProcessLookupError:
        pass


def broker():
    config = json.loads(sys.stdin.readline())
    jobs = []
    for job_id in config["job_ids"]:
        job_output = subprocess.check_output(
            ["scontrol", "show", "job", str(job_id), "-o"], text=True, timeout=30)
        job = dict(re.findall(r"(\S+?)=(\S+)", job_output))
        if job.get("JobState") != "RUNNING":
            raise RuntimeError(f"Vulcan job {job_id} is not RUNNING: {job.get('JobState')}")
        if not job.get("UserId", "").endswith(f"({os.getuid()})"):
            raise RuntimeError(f"Vulcan job {job_id} does not belong to the SSH user")
        capacity = int(job["NumCPUs"]) // 2
        if capacity < 1:
            raise RuntimeError(f"Vulcan job {job_id} needs at least two CPUs")
        jobs.append({"id": job_id, "slots": capacity, "nodes": job["NodeList"],
                     "cpus": int(job["NumCPUs"])})
    slots = sum(job["slots"] for job in jobs)
    available = Queue()
    # Interleave the initial slots so even a small batch uses both allocations.
    for index in range(max(job["slots"] for job in jobs)):
        for job in jobs:
            if index < job["slots"]:
                available.put(job["id"])
    python = os.path.expandvars(os.path.expanduser(config["python"]))
    env = os.environ.copy()
    # Do not inherit submission defaults from another login-shell allocation.
    for key in list(env):
        if key.startswith(("SLURM_", "SRUN_", "SBATCH_")):
            env.pop(key)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = "1"
    probe = subprocess.run(
        [python, "-c", "import sys,numpy,scipy; assert sys.version_info >= (3,10); "
         "print(numpy.__version__)"], env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45)
    if probe.returncode:
        raise RuntimeError(f"Vulcan Python environment is not ready ({python}): "
                           f"{probe.stderr[-4000:]}")
    # Validate the shipped sandbox against the selected remote Python as well.
    check = subprocess.run([python, "-c", "import sys; compile(sys.stdin.read(),"
                            "'sandbox.py','exec')"], input=config["sandbox_source"],
                           text=True, env=env, capture_output=True, timeout=15)
    if check.returncode:
        raise RuntimeError(f"Vulcan Python cannot load the sandbox: {check.stderr[-4000:]}")

    lock = threading.Lock()
    output_lock = threading.Lock()
    active = set()
    stopping = threading.Event()

    def send(message):
        with output_lock:
            emit(message)

    def evaluate(request):
        request_id = request.pop("id")
        job_id = available.get()
        process = None
        stderr_reader = None
        diagnostics = []
        try:
            command = [
                "srun", f"--jobid={job_id}", "--exact", "--nodes=1",
                "--ntasks=1", "--cpus-per-task=2", "--hint=nomultithread",
                "--cpu-bind=threads", "--mem=0", "--gres=none",
                "--quit-on-interrupt", "--unbuffered",
                python, "-u", "-c", config["worker_source"], "compute",
            ]
            with lock:
                if stopping.is_set():
                    return
                process = subprocess.Popen(
                    command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, text=True, env=env,
                    start_new_session=True)
                active.add(process)
            # Drain Slurm diagnostics while waiting for resources, with a bound.

            def drain_stderr():
                while True:
                    chunk = process.stderr.read(4096)
                    if not chunk:
                        break
                    diagnostics.append(chunk)
                    if len(diagnostics) > 4:
                        del diagnostics[0]

            stderr_reader = threading.Thread(target=drain_stderr, daemon=True)
            stderr_reader.start()
            request["sandbox_source"] = config["sandbox_source"]
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.close()
            terminal = None
            for line in process.stdout:
                event = json.loads(line)
                if event["event"] in ("result", "error"):
                    terminal = event
                else:
                    send({**event, "id": request_id})
            process.wait()
            stderr_reader.join()
            if process.returncode or terminal is None:
                raise RuntimeError(
                    f"Slurm job {job_id} step exited {process.returncode}: "
                    f"{''.join(diagnostics)[-4000:]}")
            send({**terminal, "id": request_id})
        except Exception as error:
            # A failed stdin write must retain the Slurm reason, too.
            if process is not None:
                stop_step(process)
                if stderr_reader is not None:
                    stderr_reader.join()
            send({"id": request_id, "event": "error", "error":
                  f"Slurm job {job_id} evaluation failed: {error}; "
                  f"exit={process.returncode if process is not None else 'not launched'}; "
                  f"{''.join(diagnostics)[-4000:]}"})
        finally:
            try:
                if process is not None:
                    stop_step(process)
                    if stderr_reader is not None:
                        stderr_reader.join()
                    for stream in (process.stdin, process.stdout, process.stderr):
                        try:
                            stream.close()
                        except OSError:
                            pass
                    with lock:
                        active.discard(process)
            finally:
                available.put(job_id)

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=slots)
    try:
        send({"event": "ready", "slots": slots, "jobs": jobs,
              "nodes": "; ".join(job["nodes"] for job in jobs),
              "cpus": sum(job["cpus"] for job in jobs), "numpy": probe.stdout.strip()})
        for line in sys.stdin:
            request = json.loads(line)
            if request.get("event") == "close":
                break
            pool.submit(evaluate, request)
    finally:
        stopping.set()
        with lock:
            processes = list(active)
        # Cancel running and queued steps on EOF/disconnection as well as close.
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(processes))) as cleanup:
            list(cleanup.map(stop_step, processes))
        pool.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    def interrupted(_signum, _frame):
        raise SystemExit(1)

    signal.signal(signal.SIGHUP, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        if sys.argv[-1] == "compute":
            compute()
        else:
            broker()
    except Exception as error:
        emit({"event": "error", "error": str(error)})
        sys.exit(1)
