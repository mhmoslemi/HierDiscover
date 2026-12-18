"""Restore a completed checkpoint and optionally replay its evaluated batch."""

from contextlib import ExitStack, contextmanager
import fcntl
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import zlib

from evaluation.nibi_worker import InfrastructureError, read


def skipped_ahc_evaluation(meta):
    return (meta.get("status") == "evaluation_failed"
            and meta.get("failure_kind") == "infrastructure"
            and isinstance(meta.get("msg"), str) and bool(meta["msg"]))


def _validate_local_batch(rows, cfg, *, allow_pending=False):
    """Check all saved inputs before starting the trainer or rewriting any results."""
    from experiment_io import load_rollout_logprobs
    from models.coder_profiles import PACKED_GPT_OSS_PROFILES, _model_basename

    order = set()
    skipped_count = 0
    for row in rows:
        meta, path = row["meta"], row["path"]
        evaluated = meta.get("status") == "evaluated"
        skipped = cfg.problem in {"ahc039", "ahc058"} and skipped_ahc_evaluation(meta)
        skipped_count += skipped
        if not evaluated and not skipped and not (allow_pending and meta.get("status") == "evaluation_pending"):
            raise InfrastructureError(f"Invalid saved evaluation status: {path}")
        if evaluated:
            index = meta.get("evaluation_order")
            if type(index) is not int or not 0 <= index < len(rows) or index in order:
                raise InfrastructureError(f"Invalid saved evaluation order: {path}")
            order.add(index)
        saved_model = meta.get("model_name")
        model_matches = (saved_model == cfg.coder_model_name or (
            _model_basename(saved_model) in PACKED_GPT_OSS_PROFILES
            and _model_basename(saved_model) == _model_basename(cfg.coder_model_name)))
        if (not model_matches
                or meta.get("advantage_mode", "entropic") != cfg.advantage_mode
                or bool(meta.get("context_short", False)) != cfg.context_short):
            raise InfrastructureError(f"Saved local policy settings changed: {path}")
        if evaluated and (any(type(meta.get(key)) is not bool for key in ("valid", "parsed", "ran"))
                or not {"raw_score", "poisson", "failure_kind", "msg", "sandbox_stdout"} <= meta.keys()):
            raise InfrastructureError(f"Incomplete saved local evaluation: {path}")
        scores = ["reward"] if evaluated else []
        if evaluated and meta["valid"]:
            scores.append("raw_score")
            if cfg.problem == "denoising":
                scores.extend(("poisson", "mse", "mse_normalized", "poisson_normalized"))
        if any(type(meta.get(key)) not in (int, float) or not math.isfinite(meta[key]) for key in scores):
            raise InfrastructureError(f"Invalid saved local scores: {path}")
        base = path.with_suffix("").with_suffix("")
        behavior = base.with_suffix(".behavior_logprobs.zlib")
        try:
            values = load_rollout_logprobs(behavior)
        except (OSError, ValueError, zlib.error) as error:
            raise InfrastructureError(f"Cannot load saved behavior logprobs: {behavior}") from error
        if not values or len(values) != meta["n_response_tokens"]:
            raise InfrastructureError(f"Saved behavior logprobs do not match response tokens: {behavior}")
        reference = base.with_suffix(".reference_logprobs.zlib")
        if reference.is_file():
            try:
                values = load_rollout_logprobs(reference)
            except (OSError, ValueError, zlib.error) as error:
                raise InfrastructureError(f"Cannot load saved reference logprobs: {reference}") from error
            if len(values) != meta["n_response_tokens"]:
                raise InfrastructureError(f"Saved reference logprobs do not match response tokens: {reference}")
    if not skipped_count and order != set(range(len(order))):
        raise InfrastructureError("Saved evaluations must have a contiguous completion order")


def saved_denoising_result(meta, code):
    """Use the original verifier output and the Python block decoded from the saved IDs."""
    from problems.base import RewardResult

    if meta["parsed"] != bool(code):
        raise InfrastructureError(
            f"Saved denoising code differs at group {meta['group']} rollout {meta['rollout']}")
    metrics = {key: meta[key] for key in (
        "mse", "poisson", "mse_normalized", "poisson_normalized", "sandbox_stderr", "sandbox_traceback"
    ) if key in meta and meta[key] is not None}
    return RewardResult(
        reward=meta["reward"], raw_score=meta["raw_score"], poisson=meta["poisson"],
        valid=meta["valid"], parsed=meta["parsed"], ran=meta["ran"],
        failure_kind=meta["failure_kind"], msg=meta["msg"], stdout=meta["sandbox_stdout"],
        code=code or "", construction=[] if meta["valid"] else None, metrics=metrics)


def saved_ac2_result(meta, code):
    """Recover the recorded reward without rerunning or rescoring a construction."""
    from problems.base import RewardResult

    if meta["parsed"] != bool(code):
        raise InfrastructureError(
            f"Saved AC2 code differs at group {meta['group']} rollout {meta['rollout']}")
    construction = meta.get("construction")
    if isinstance(construction, str):
        construction = json.loads(construction)
    metrics = {key: meta[key] for key in ("sandbox_stderr", "manual_recovery") if key in meta}
    if meta["valid"] and not construction:
        metrics["recovered_without_construction"] = True
    return RewardResult(
        reward=meta["reward"], raw_score=meta["raw_score"], valid=meta["valid"],
        parsed=meta["parsed"], ran=meta["ran"], poisson=meta.get("poisson"),
        failure_kind=meta["failure_kind"], msg=meta["msg"], stdout=meta["sandbox_stdout"],
        code=code or "", construction=construction, metrics=metrics)


def saved_ahc_result(meta, response):
    """Restore the recorded public-case outcome and its original C++ program."""
    from generation.output_validation import ttt_cpp_program
    from problems.base import RewardResult

    code = ttt_cpp_program(response)
    if meta["parsed"] != bool(code):
        raise InfrastructureError(
            f"Saved AHC code differs at group {meta['group']} rollout {meta['rollout']}")
    metrics = {key: value for key, value in meta.items() if key.startswith("ahc_")}
    return RewardResult(
        reward=meta["reward"], raw_score=meta["raw_score"], valid=meta["valid"],
        parsed=meta["parsed"], ran=meta["ran"], poisson=meta.get("poisson"),
        failure_kind=meta["failure_kind"], msg=meta["msg"], stdout=meta["sandbox_stdout"],
        code=code, construction=[], metrics=metrics)


class SavedStepPool:
    """Replay verified results without starting evaluators or submitting work."""

    def __init__(self, run_dir, step, cfg, *, allow_pending=False):
        self.run = Path(run_dir)
        self.step = step
        self.cfg = cfg
        self.resources = ExitStack()
        self.allow_pending = allow_pending
        self.pending_count = 0
        self.skipped_count = 0

    def __enter__(self):
        from evaluation.nibi import partial_rollouts
        from experiment_io import ROLLOUT_CONFIG_KEYS

        try:
            for path in (self.run / ".resume.lock", *(self.run / name / "controller.lock"
                         for name in ("evaluation_routes", "nibi_eval", "vulcan_eval")
                         if (self.run / name).exists())):
                handle = self.resources.enter_context(path.open("a"))
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise InfrastructureError("Stop the running trainer before finishing its pending step") from error
            path = self.run / f"step{self.step:02d}" / f"step{self.step:02d}.parents.json"
            saved = read(path).get("rollout_config", {})
            ahc_replay = self.cfg.evaluation_backend == "local" and self.cfg.problem in {"ahc039", "ahc058"}
            if self.cfg.evaluation_backend == "local" and self.cfg.problem in {"ac2", "ahc039", "ahc058"}:
                if self.allow_pending:
                    raise InfrastructureError("Saved replay requires every evaluation to have a recorded outcome")
                for key in ("groups_per_step", "group_size"):
                    if type(saved.get(key)) is not int or saved[key] < 1:
                        raise InfrastructureError(f"Invalid saved batch setting: {key}")
                    setattr(self.cfg, key, saved[key])
            rows = partial_rollouts(self.run, self.step, self.cfg)
            if (rows is None or len(rows) != self.cfg.groups_per_step * self.cfg.group_size
                    or (not self.allow_pending and any(row["meta"].get("status") != "evaluated"
                        and not (ahc_replay and skipped_ahc_evaluation(row["meta"])) for row in rows))):
                raise InfrastructureError("--finish-pending-step requires every rollout to be saved and evaluated")
            saved.setdefault("context_short", False)
            for key in (*ROLLOUT_CONFIG_KEYS, "rollout_prompt_revision"):
                if key not in saved or saved[key] != getattr(self.cfg, key):
                    raise InfrastructureError(f"Saved pending-step setting changed: {key}; restore the original launch config")
            if self.cfg.evaluation_backend == "local":
                _validate_local_batch(rows, self.cfg, allow_pending=self.allow_pending)
                if self.cfg.problem == "ac2":
                    missing = sum(bool(row["meta"]["valid"]) and not row["meta"].get("construction") for row in rows)
                    if missing:
                        print(f"[resume] {missing} saved AC2 results have code and scores but no saved height arrays; "
                              "reusing those results without reconstructing or reevaluating them", flush=True)
            elif self.allow_pending:
                raise InfrastructureError("Pending evaluation recovery requires local denoising")
            self.rows = rows
            self.skipped_count = sum(skipped_ahc_evaluation(row["meta"]) for row in rows) if ahc_replay else 0
            if self.skipped_count == len(rows):
                raise InfrastructureError("AHC has no completed evaluations to train on; saved rollouts were preserved")
            self.pending_count = sum(row["meta"].get("status") != "evaluated" for row in rows) - self.skipped_count
            if self.skipped_count:
                print(f"[resume] excluding {self.skipped_count} unscored AHC infrastructure failures; "
                      "their artifacts are preserved and no evaluations will be repeated", flush=True)
            self.identities = {f"step{self.step}-group{row['meta']['group']}-rollout{row['meta']['rollout']}"
                               for row in rows}
            return self
        except BaseException:
            self.resources.close()
            raise

    def submit(self, identity, text, parent, final_answer_text=None):
        from concurrent.futures import Future
        from dataclasses import asdict
        from evaluation.nibi import CONFIG_KEYS, NibiEvaluator
        from evaluation.nibi_worker import canonical, digest

        if identity not in self.identities:
            raise InfrastructureError(f"No saved rollout for {identity}; refusing new evaluation")
        inputs = {"text": text, "parent": asdict(parent), "final_answer": final_answer_text}
        backend = self.cfg.evaluation_backend
        if backend == "mixed":
            assignment = read(self.run / "evaluation_routes" / "assignments" / f"{identity}.json")
            if assignment["digest"] != digest(inputs):
                raise InfrastructureError(f"Saved evaluation inputs changed: {identity}")
            backend = assignment["backend"]
        if backend == "local":
            reward = read(self.run / "evaluation_routes" / "results" / f"{identity}.json")
            request = {"id": identity, "digest": digest(inputs)}
            result = dict(request, reward=reward)
        else:
            directory = self.run / f"{backend}_eval"
            contract = read(directory / "identity.json")["contract"]
            for key in CONFIG_KEYS:
                default = False if key == "context_short" else None
                if canonical(contract["config"].get(key, default)) != canonical(getattr(self.cfg, key, default)):
                    raise InfrastructureError(f"Saved evaluation setting changed: {key}")
            payload = {"response": text, "parent": asdict(parent), "final_answer": final_answer_text,
                       "config": contract["config"], "deployment": contract["deployment"]}
            request = read(directory / "requests" / f"{identity}.json")
            if request["digest"] != digest(payload) or digest(request["payload"]) != request["digest"]:
                raise InfrastructureError(f"Saved evaluation inputs changed: {identity}")
            result = read(directory / "results" / f"{identity}.json")
        future = Future()
        future.set_result(NibiEvaluator._reward(request, result))
        return future

    def shutdown(self, wait=True):
        pass

    def __exit__(self, *error):
        self.resources.close()


@contextmanager
def restart_from_checkpoint(run_dir, next_step, *, local_only):
    run = Path(run_dir)
    with (run / ".resume.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise InfrastructureError("Another trainer is already resuming this run") from error
        # A copied/stale checkpoint can lag behind completed step artifacts.
        # Never classify those completed steps as unfinished or move them away.
        steps = [path for path in run.glob("step[0-9]*")
                 if path.name[4:].isdigit() and int(path.name[4:]) >= next_step]
        for directory in sorted(steps):
            summary = directory / f"{directory.name}.summary.json"
            if summary.is_file() and read(summary).get("completed"):
                raise InfrastructureError(
                    f"Completed {directory.name} is newer than checkpoint next_step={next_step}; "
                    "restore its matching training_state.pt and adapter before resuming. "
                    "No step artifacts were moved.")
        # TriMul commits the full generated batch before exiting its trainer.
        # A failed guard/evaluator must resume that handoff, not archive it and
        # generate different stochastic candidates on an ordinary --resume.
        batch_path = run / f"step{next_step:02d}" / "trimul_evaluation.json"
        if batch_path.is_file():
            batch = read(batch_path)
            if (batch.get("step") != next_step
                    or batch.get("config", {}).get("problem_type") != "trimul"):
                raise InfrastructureError(f"Invalid saved TriMul evaluation handoff: {batch_path}")
            print(f"[resume] preserving saved TriMul step {next_step} for evaluation/training", flush=True)
            yield
            return
        with ExitStack() as controllers:
            directories = [run / name for name in ("evaluation_routes", "nibi_eval", "vulcan_eval")]
            for directory in [*directories, run / "shared_eval"]:
                if directory.exists():
                    handle = controllers.enter_context((directory / "controller.lock").open("a"))
                    try:
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as error:
                        raise InfrastructureError("Stop the running trainer before resuming") from error

            for directory in directories[1:]:
                path = directory / "identity.json"
                if local_only or not path.is_file():
                    continue
                from evaluation.force_release import force_release_workers
                from evaluation.nibi import SSHTransport

                identity = read(path)
                host, python, root = identity["endpoint"]
                # Older single-Vulcan runs also used the nibi_eval directory.
                backend = identity.get("backend") or (
                    "vulcan" if directory.name == "vulcan_eval"
                    or (directory.name == "nibi_eval" and not directories[0].exists()
                        and read(run / "config.json").get("evaluation_backend") == "vulcan")
                    else "nibi")
                cfg = SimpleNamespace(evaluation_backend=backend, nibi_host=host,
                                      nibi_python=python, nibi_root=root)
                transport = SSHTransport(cfg, identity["run_id"], {})
                try:
                    print(f"[{backend}] releasing this run's old evaluator workers; allocations kept", flush=True)
                    force_release_workers(transport, identity, backend)
                finally:
                    transport.close()

            paths = [*directories, run / ".remote_step_restart.json"]
            paths.extend(steps)
            paths = [path for path in paths if path.exists()]
            if paths:
                backup_root = run / "_restarted_steps"
                backup_root.mkdir(exist_ok=True)
                backup = Path(tempfile.mkdtemp(prefix=f"step{next_step:02d}_", dir=backup_root))
                for path in paths:
                    target = backup / path.relative_to(run)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    path.rename(target)
                print(f"[resume] discarded unfinished work; backup: {backup}", flush=True)
            print(f"[resume] restoring checkpoint; step {next_step} starts fresh", flush=True)
        # Keep the run lock until this trainer exits, including model loading.
        yield
