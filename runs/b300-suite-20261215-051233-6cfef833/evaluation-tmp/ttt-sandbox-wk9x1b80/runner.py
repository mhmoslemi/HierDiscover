
import os
import sys
import pickle
import traceback
import importlib.util
import multiprocessing as mp

STDOUT_PATH = "/home/mhm/HierDiscover/runs/b300-suite-20261215-051233-6cfef833/evaluation-tmp/ttt-sandbox-wk9x1b80/program.py.stdout"
STDERR_PATH = "/home/mhm/HierDiscover/runs/b300-suite-20261215-051233-6cfef833/evaluation-tmp/ttt-sandbox-wk9x1b80/program.py.stderr"
CAPTURE_LIMIT_BYTES = int(os.environ.pop(
    "TTT_SANDBOX_CAPTURE_LIMIT_BYTES", "262144"))
MAX_CPUS = 2
PROGRAM_PATH = "/home/mhm/HierDiscover/runs/b300-suite-20261215-051233-6cfef833/evaluation-tmp/ttt-sandbox-wk9x1b80/program.py"
FUNCTION_NAME = "construct_function"
RESULTS_PATH = "/home/mhm/HierDiscover/runs/b300-suite-20261215-051233-6cfef833/evaluation-tmp/ttt-sandbox-wk9x1b80/program.py.pkl"

sys.path.insert(0, os.path.dirname(PROGRAM_PATH))

if MAX_CPUS is not None:
    import concurrent.futures as _futures
    import concurrent.futures.process as _process

    class _CappedProcessPoolExecutor(_process.ProcessPoolExecutor):
        def __init__(self, max_workers=None, mp_context=None, initializer=None,
                     initargs=(), **kwargs):
            workers = MAX_CPUS if max_workers is None else max(1, min(int(max_workers), MAX_CPUS))
            super().__init__(
                max_workers=workers, mp_context=mp_context or mp.get_context("spawn"),
                initializer=initializer, initargs=initargs, **kwargs)

    _futures.ProcessPoolExecutor = _process.ProcessPoolExecutor = _CappedProcessPoolExecutor


# Match TTT's best-effort unlink behavior, including repeated deletion.
try:
    from multiprocessing import shared_memory as _shared_memory

    class _PatchedSharedMemory(_shared_memory.SharedMemory):
        def unlink(self):
            try:
                super().unlink()
            except FileNotFoundError:
                pass
            except Exception:
                pass

    _shared_memory.SharedMemory = _PatchedSharedMemory
except Exception:
    pass


class _BoundedCapture:
    """Text/binary-compatible prefix capture with a hard byte ceiling."""

    encoding = "utf-8"
    errors = "replace"

    def __init__(self, path, fd):
        self._stream = open(path, "wb", buffering=0)
        self._fd = int(fd)
        self._remaining = max(0, CAPTURE_LIMIT_BYTES)
        self._truncated = False
        # Support the common ``sys.stdout.buffer.write(...)`` form without
        # exposing the real file descriptor to native libraries. Native fd 1/2
        # remains /dev/null, so C extensions cannot bypass the byte ceiling.
        self.buffer = self

    def write(self, value):
        original_length = len(value) if hasattr(value, "__len__") else 0
        if self._remaining <= 0:
            return original_length
        if isinstance(value, bytes):
            truncated = len(value) > self._remaining
            data = value[:self._remaining]
        else:
            rendered = str(value)
            # Bound encoding work too: after capture fills, pathological print
            # loops must not keep allocating a huge temporary bytes object.
            prefix = rendered[:self._remaining]
            data = prefix.encode(self.encoding, errors=self.errors)
            truncated = (
                len(prefix) < len(rendered) or len(data) > self._remaining)
        if not truncated and len(data) <= self._remaining:
            self._stream.write(data)
            self._remaining -= len(data)
            return original_length
        marker = b"\n[... sandbox output truncated ...]\n"
        keep = max(0, self._remaining - len(marker))
        if keep:
            self._stream.write(data[:keep])
        marker_room = self._remaining - keep
        if marker_room:
            self._stream.write(marker[:marker_room])
        self._remaining = 0
        self._truncated = True
        return original_length

    def flush(self):
        self._stream.flush()

    def close(self):
        self._stream.close()

    def fileno(self):
        # fd 1/2 is deliberately /dev/null in the Popen configuration below.
        return self._fd

    def isatty(self):
        return False


def _main():
    # Spawned imports must not truncate the parent's capture files.
    if __name__ == "__main__":
        if not os.environ.pop("TTT_SANDBOX_STDOUT_FEEDBACK", ""):
            sys.stdout = _BoundedCapture(STDOUT_PATH, 1)
        sys.stderr = _BoundedCapture(STDERR_PATH, 2)

    # Descendants inherit the optional memory limit and the assigned CPU mask.
    memory_limit = int(os.environ.pop("TTT_SANDBOX_MEMORY_LIMIT_BYTES", "0") or 0)
    if memory_limit > 0 and sys.platform.startswith("linux"):
        try:
            import resource
            current_soft, current_hard = resource.getrlimit(resource.RLIMIT_AS)
            effective_limit = memory_limit
            if current_hard != resource.RLIM_INFINITY:
                effective_limit = min(effective_limit, int(current_hard))
            resource.setrlimit(resource.RLIMIT_AS, (effective_limit, effective_limit))
        except Exception as limit_error:
            raise RuntimeError("failed to apply sandbox memory limit: " + str(limit_error))

    cpu_id = os.environ.pop("TTT_EVAL_CPU_ID", "")
    if cpu_id:
        if not hasattr(os, "sched_setaffinity"):
            raise RuntimeError("isolated evaluation requires Linux CPU affinity")
        os.sched_setaffinity(0, {int(cpu_id)})

    mp.set_start_method("spawn", force=True)
    try:
        spec = importlib.util.spec_from_file_location("program", PROGRAM_PATH)
        program = importlib.util.module_from_spec(spec)
        sys.modules["program"] = program
        spec.loader.exec_module(program)
        fn = getattr(program, FUNCTION_NAME)
        result = fn()
        with open(RESULTS_PATH, "wb") as f:
            pickle.dump({"ok": True, "value": result}, f)
    except Exception as e:
        tb = traceback.format_exc()
        try:
            with open(RESULTS_PATH, "wb") as f:
                pickle.dump({"ok": False, "error": str(e), "traceback": tb}, f)
        except Exception:
            pass
        sys.stderr.write(tb)
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass


# Match TTT: importing the runner during spawn re-enters the candidate.
_main()
