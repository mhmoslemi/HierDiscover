"""Actual broker/worker/sandbox processes; only Slurm placement is simulated."""

import base64
from collections import Counter
import json
import os
from pathlib import Path
import pickle
from queue import Empty, Queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from evaluation import vulcan_worker


RANK_ENTRY = r'''
import os, pathlib, runpy, sys
rank = int(os.environ["SLURM_PROCID"])
base = int(os.environ["SLURM_JOB_ID"]) * 4 + rank * 2
os.sched_getaffinity = lambda _pid: {base, base + 1}
original = pathlib.Path.read_text
def read_text(path, *args, **kwargs):
    if str(path).startswith("/sys/devices/system/cpu/"):
        return "0" if path.name == "physical_package_id" else path.parts[5].removeprefix("cpu")
    return original(path, *args, **kwargs)
pathlib.Path.read_text = read_text
sys.argv = [sys.argv[1], "worker", sys.argv[2]]
runpy.run_path(sys.argv[0], run_name="__main__")
'''


FAKE_SRUN = r'''
import json,os,pathlib,signal,subprocess,sys,time
args = sys.argv[1:]
job = int(next(arg.split("=",1)[1] for arg in args if arg.startswith("--jobid=")))
tasks = int(next(arg.split("=",1)[1] for arg in args if arg.startswith("--ntasks=")))
trace = pathlib.Path(os.environ["FAKE_TRACE"])
def record(event):
    with trace.open("a") as output:output.write(json.dumps(event)+"\n")
record({"event":"launch","job":job,"tasks":tasks,"pid":os.getpid(),"args":args})
if os.environ.get("FAIL_FIRST") == "1" and job == 1:
    try:
        descriptor=os.open(str(trace)+".failed",os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        os.close(descriptor)
        print("specific Slurm pthread_create Resource temporarily unavailable",file=sys.stderr,flush=True)
        sys.exit(7)
    except FileExistsError:pass
index = args.index("-u")
source,config=args[index+1],args[-1]
children=[]
def stop(_signum=None,_frame=None):
    for child in children:
        if child.poll() is None:child.terminate()
    for child in children:
        try:child.wait(timeout=3)
        except subprocess.TimeoutExpired:child.kill();child.wait()
    sys.exit(0)
signal.signal(signal.SIGINT,stop)
signal.signal(signal.SIGTERM,stop)
try:
    for rank in range(tasks):
        child=subprocess.Popen([sys.executable,"-u",os.environ["FAKE_RANK_ENTRY"],source,config],
                               env=dict(os.environ,SLURM_PROCID=str(rank),SLURM_JOB_ID=str(job),SLURM_STEP_ID="0"))
        children.append(child)
        record({"event":"rank","job":job,"rank":rank,"pid":child.pid})
    while True:
        if any(child.poll() is not None for child in children):stop()
        time.sleep(0.02)
finally:
    for child in children:
        if child.poll() is None:child.kill()
'''


class Harness:
    def __init__(self, *, fail_first=False, source=None, prohibit_threads=True):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.trace = self.root / "trace.jsonl"
        entry = self.root / "rank.py"
        entry.write_text(RANK_ENTRY)
        scontrol = self.root / "scontrol"
        scontrol.write_text(
            f"#!{sys.executable}\nimport os\n"
            "print(f'JobState=RUNNING UserId=test({os.getuid()}) NumCPUs=4 NumNodes=1 NodeList=fake')\n")
        srun = self.root / "srun"
        srun.write_text(f"#!{sys.executable}\n" + FAKE_SRUN)
        for path in (scontrol, srun):path.chmod(0o700)
        source = source or Path(vulcan_worker.__file__).read_text()
        broker_file = self.root / "broker.py"
        broker_file.write_text(source)
        command = [sys.executable, "-u", str(broker_file)]
        if prohibit_threads:
            command = [sys.executable, "-u", "-c",
                       "import runpy,threading,sys,socket\n"
                       "socket.gethostbyname=lambda _name:'127.0.0.1'\n"
                       "def forbidden(*args,**kwargs):raise RuntimeError('broker thread creation prohibited')\n"
                       "threading.Thread.start=forbidden\n"
                       "runpy.run_path(sys.argv[1],run_name='__main__')", str(broker_file)]
        environment = dict(os.environ, HOME=str(self.root),
                           PATH=str(self.root)+os.pathsep+os.environ["PATH"],
                           FAKE_TRACE=str(self.trace), FAKE_RANK_ENTRY=str(entry),
                           FAIL_FIRST="1" if fail_first else "0")
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True, env=environment)
        self.events = Queue()
        self.seen = []
        self.errors = []
        def read():
            try:
                for line in self.process.stdout:self.events.put(json.loads(line))
            finally:self.events.put({"event":"eof"})
        self.reader = threading.Thread(target=read, daemon=True)
        self.stderr = threading.Thread(target=lambda:self.errors.extend(self.process.stderr), daemon=True)
        self.reader.start();self.stderr.start()
        sandbox = Path(vulcan_worker.__file__).with_name("sandbox.py").read_text()
        self.send({"job_ids":[1,2],"python":sys.executable,
                   "worker_source":source,"sandbox_source":sandbox})

    def send(self, value):
        self.process.stdin.write(json.dumps(value)+"\n")
        self.process.stdin.flush()

    def next(self, timeout=15):
        try:event=self.events.get(timeout=timeout)
        except Empty:raise AssertionError("Broker response timed out: "+"".join(self.errors)[-2000:])
        self.seen.append(event)
        if event["event"] == "eof":
            raise AssertionError("Broker exited: "+"".join(self.errors)[-2000:])
        if event["event"] == "error" and "id" not in event:
            raise AssertionError("Broker failed: "+event["error"])
        return event

    def ready(self):
        limit=time.monotonic()+15
        while time.monotonic()<limit:
            event=self.next(timeout=max(0.1,limit-time.monotonic()))
            if event["event"] == "ready":return event
        raise AssertionError("Pool did not become ready")

    def request(self, index, code, timeout=5):
        self.send({"id":index,"code":code,"entrypoint":"run","timeout_s":timeout,
                   "hard_timeout":True,"stdout_feedback":True})

    def collect(self, count, timeout=15):
        result={};limit=time.monotonic()+timeout
        while len(result)<count:
            event=self.next(timeout=max(0.1,limit-time.monotonic()))
            if event["event"] == "result":
                result[event["id"]]=pickle.loads(base64.b64decode(event["payload"]))
            elif event["event"] == "error":result[event["id"]]={"infrastructure_error":event["error"]}
        return result

    def history(self):
        return [json.loads(line) for line in self.trace.read_text().splitlines()] if self.trace.exists() else []

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:self.process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                self.process.kill();self.process.wait(timeout=3)
        self.reader.join(timeout=2);self.stderr.join(timeout=2)
        self.process.stdout.close();self.process.stderr.close()
        self.temporary.cleanup()


class PersistentPoolTests(unittest.TestCase):
    def harness(self, **kwargs):
        harness=Harness(**kwargs)
        self.addCleanup(harness.close)
        return harness

    def test_many_evaluations_reuse_two_launchers_and_need_no_broker_threads(self):
        harness=self.harness()
        self.assertEqual(harness.ready()["slots"],4)
        for batch in range(5):
            for index in range(4):harness.request(batch*4+index,f"def run(): return {batch*4+index}")
            results=harness.collect(4)
            self.assertTrue(all(item["ok"] for item in results.values()))
        launches=[event for event in harness.history() if event["event"]=="launch"]
        self.assertEqual(len(launches),2)
        self.assertEqual({event["job"] for event in launches},{1,2})
        self.assertTrue(all("--mpi=none" in event["args"] and "--cpus-per-task=2" in event["args"] for event in launches))

    def test_bad_program_and_timeout_leave_workers_usable(self):
        harness=self.harness();harness.ready()
        harness.request(1,"def run(): raise ValueError('bad candidate')")
        harness.request(2,"import time\ndef run(): time.sleep(5)",timeout=0.15)
        results=harness.collect(2)
        self.assertFalse(results[1]["ok"]);self.assertIn("bad candidate",results[1]["error"])
        self.assertFalse(results[2]["ok"]);self.assertIn("Timeout",results[2]["error"])
        harness.request(3,"def run(): return 42")
        self.assertEqual(harness.collect(1)[3]["value"],42)
        self.assertEqual(sum(event["event"]=="launch" for event in harness.history()),2)

    def test_simultaneous_large_results_are_not_interleaved(self):
        harness=self.harness();harness.ready()
        for index in range(4):harness.request(index,f"def run(): return '{index}' * 2000000")
        results=harness.collect(4)
        self.assertEqual([results[index]["value"] for index in range(4)],
                         [str(index)*2000000 for index in range(4)])

    def test_launch_resource_failure_is_reported_and_pool_recovers(self):
        harness=self.harness(fail_first=True)
        harness.ready()
        notices=[event for event in harness.seen if event["event"]=="notice"]
        self.assertTrue(any("Resource temporarily unavailable" in event["message"] for event in notices))
        harness.request(1,"def run(): return 'recovered'")
        self.assertEqual(harness.collect(1)[1]["value"],"recovered")

    def test_worker_loss_completes_affected_requests_and_other_pool_continues(self):
        harness=self.harness();harness.ready()
        for index in range(4):harness.request(index,"import time\ndef run(): time.sleep(0.5); return 7")
        while not any(event["event"]=="deadline" for event in harness.seen):harness.next()
        target=next(event for event in harness.history() if event["event"]=="rank" and event["job"]==1)
        os.kill(target["pid"],signal.SIGKILL)
        results=harness.collect(4)
        self.assertTrue(any("infrastructure_error" in result for result in results.values()))
        self.assertTrue(any(result.get("value")==7 for result in results.values()))
        time.sleep(2.5)
        harness.request(9,"def run(): return 'still usable'")
        self.assertEqual(harness.collect(1)[9]["value"],"still usable")

    def test_broker_eof_reaps_workers_and_active_programs(self):
        harness=self.harness();harness.ready()
        for index in range(4):harness.request(index,"import time\ndef run(): time.sleep(60)",timeout=90)
        while not any(event["event"]=="deadline" for event in harness.seen):harness.next()
        workers=[event["pid"] for event in harness.history() if event["event"]=="rank"]
        harness.process.stdin.close()
        harness.process.wait(timeout=12)
        limit=time.monotonic()+3
        for pid in workers:
            while True:
                try:os.kill(pid,0)
                except ProcessLookupError:break
                self.assertLess(time.monotonic(),limit,"Worker survived its broker")
                time.sleep(0.02)


if __name__ == "__main__":unittest.main()
