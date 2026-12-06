"""Discard unfinished work before restoring a completed training checkpoint."""

from contextlib import ExitStack, contextmanager
import fcntl
from pathlib import Path
import tempfile
from types import SimpleNamespace

from evaluation.nibi_worker import InfrastructureError, read


@contextmanager
def restart_from_checkpoint(run_dir, next_step, *, local_only):
    run = Path(run_dir)
    with (run / ".resume.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise InfrastructureError("Another trainer is already resuming this run") from error
        with ExitStack() as controllers:
            directories = [run / name for name in ("evaluation_routes", "nibi_eval", "vulcan_eval")]
            for directory in directories:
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

            paths = [*directories, run / ".remote_step_restart.json",
                     run / ".exact_sharded_recovery.json"]
            paths.extend(run.glob(".exact_spo_rs_overflow_step*.pt*"))
            for parent in (run, run / "critic"):
                paths.extend(path for path in parent.glob("step[0-9]*")
                             if path.name[4:].isdigit() and int(path.name[4:]) >= next_step)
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
