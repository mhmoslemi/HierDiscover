"""Wrap CPU admission around the pinned AHC implementation, without altering it."""

from evaluation.cpu_lease import evaluation_cpu

_original_case = None


def run_shared_case(*args, **kwargs):
    from examples.ahc.lib.tool_wrappers.case_runner import run_single_case_remote
    with evaluation_cpu():
        return (_original_case or run_single_case_remote)(*args, **kwargs)


def run_shared_cases(*args, **kwargs):
    global _original_case
    from examples.ahc.lib import eval_task
    from examples.ahc.lib.tool_wrappers import case_runner

    compile_original = case_runner.run_compile_container
    case_original = case_runner.run_single_case_remote
    _original_case = case_original

    def compile_with_cpu(*args, **kwargs):
        with evaluation_cpu():
            return compile_original(*args, **kwargs)

    # This outer Ray task runs once in its own process. Each case runs in a
    # separate Ray worker, which imports the unmodified case implementation.
    case_runner.run_compile_container = compile_with_cpu
    case_runner.run_single_case_remote = run_shared_case
    try:
        return eval_task.run_cases_remote(*args, **kwargs)
    finally:
        case_runner.run_compile_container = compile_original
        case_runner.run_single_case_remote = case_original
        _original_case = None


def install_shared_execution():
    import ray
    from examples.ahc.lib import eval_task

    # The coordinator acquires a CPU only while compiling. It must not hold
    # a Ray CPU while waiting for its nested case tasks.
    eval_task._exec_fn = ray.remote(num_cpus=0, max_calls=1)(run_shared_cases)
