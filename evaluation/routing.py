"""Local-first evaluation with durable, non-migrating remote assignments."""

from concurrent.futures import Future
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
import fcntl
from pathlib import Path
import threading
from types import SimpleNamespace

from evaluation.nibi import CONFIG_KEYS, NibiEvaluator, source_bundle
from evaluation.nibi_worker import InfrastructureError, canonical, digest, publish, read, task_id
from evaluation.resume import at_checkpoint, require_checkpoint, retire_removed_backend
from problems.base import RewardResult


class EvaluationRouter:
    """Own the run's resource contract and remote clients across training steps."""

    def __init__(self, cfg, run_dir, *, evaluator_factory=NibiEvaluator, resume_step=None):
        self.directory = Path(run_dir) / "evaluation_routes"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.resources = ExitStack()
        self.remotes = {}
        try:
            handle = self.resources.enter_context((self.directory / "controller.lock").open("a"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise InfrastructureError("Another controller owns this evaluation router") from error
            contract = {
                "protocol": "execution-v1",
                "resources": cfg.evaluation,
                "config": {key: getattr(cfg, key) for key in (*CONFIG_KEYS, "isolate_eval", "cpu_pool_eval")
                           if hasattr(cfg, key)},
                "deployment": digest(source_bundle()),
            }
            path = self.directory / "contract.json"
            saved = read(path) if path.exists() else None
            if saved is not None and canonical(saved) != canonical(contract):
                boundary = at_checkpoint(run_dir, resume_step)
                if saved["resources"] != contract["resources"]:
                    require_checkpoint(run_dir, resume_step)
                if (canonical(saved["config"]) != canonical(contract["config"])
                        or ("protocol" in saved and not boundary
                            and (saved["protocol"] != contract["protocol"]
                                 or saved["deployment"] != contract["deployment"]))):
                    raise InfrastructureError("Cannot change routed evaluation settings/source on resume")
                publish(self.directory / "contract_history" / f"{digest(saved)}.json", saved, immutable=True)
                for name in ("nibi", "vulcan"):
                    if saved["resources"][name] and not contract["resources"][name]:
                        retire_removed_backend(run_dir, name, resume_step)
            for name, settings in cfg.evaluation_remotes.items():
                remote_cfg = SimpleNamespace(**(vars(cfg) | settings | {"evaluation_backend": name}))
                evaluator = evaluator_factory(remote_cfg, run_dir, directory_name=f"{name}_eval",
                                              resume_step=resume_step)
                self.resources.callback(evaluator.close)
                self.remotes[name] = evaluator
            publish(path, contract)
        except BaseException:
            self.resources.close()
            raise

    def close(self):
        self.resources.close()

    def finish(self):
        for evaluator in self.remotes.values():
            evaluator.finish()


class EvaluationStepPool:
    """Reserve a local slot at submission, then balance overflow by remote capacity."""

    def __init__(self, router, local_pool=None, evaluate=None, local_capacity=0):
        self.router = router
        self.local_pool = local_pool
        self.evaluate = evaluate
        self.local_capacity = local_capacity
        self.lock = threading.Lock()
        self.futures = {}

    def submit(self, identity, text, parent, final_answer_text=None):
        task_id(identity)
        inputs = digest({"text": text, "parent": asdict(parent), "final_answer": final_answer_text})
        with self.lock:
            path = self.router.directory / "assignments" / f"{identity}.json"
            if path.exists():
                assignment = read(path)
                if assignment["digest"] != inputs:
                    raise InfrastructureError(f"Saved evaluation inputs changed: {identity}")
                backend = assignment["backend"]
            else:
                pending = Counter(name for name, future in self.futures.values() if not future.done())
                totals = Counter(name for name, _ in self.futures.values())
                if self.local_pool is not None and pending["local"] < self.local_capacity:
                    backend = "local"
                else:
                    backend = min(self.router.remotes, key=lambda name: (
                        pending[name] / self.router.remotes[name].capacity,
                        totals[name] / self.router.remotes[name].capacity, name))
                publish(path, {"backend": backend, "digest": inputs}, immutable=True)
            if identity in self.futures:
                return self.futures[identity][1]
            if backend == "local":
                result_path = self.router.directory / "results" / f"{identity}.json"
                if result_path.exists():
                    future = Future()
                    future.set_result(RewardResult(**read(result_path)))
                else:
                    if self.local_pool is None:
                        raise InfrastructureError(f"No local capacity to resume {identity}")

                    def evaluate_and_save():
                        options = {} if final_answer_text is None else {"final_answer_text": final_answer_text}
                        result = self.evaluate(text, parent, **options)
                        publish(result_path, asdict(result), immutable=True)
                        return result

                    future = self.local_pool.submit(evaluate_and_save)
            else:
                future = self.router.remotes[backend].submit(identity, text, parent, final_answer_text)
            self.futures[identity] = (backend, future)
            return future

    def shutdown(self, wait=True):
        try:
            if self.local_pool is not None:
                self.local_pool.shutdown(wait=wait)
        finally:
            for name, evaluator in self.router.remotes.items():
                evaluator.release({future for backend, future in self.futures.values() if backend == name})
