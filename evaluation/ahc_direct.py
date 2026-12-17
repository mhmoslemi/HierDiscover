"""One AHC candidate on this process's own CPUs: compile, then the 150 cases in order.

Runs in env_cpp. It drives the pinned upstream runner through its own
sequential branch (run_cases with a single worker), so a candidate needs no Ray
cluster, ports or CPU leases. The CPU pair inherited from the shared service is
the whole reservation: two CPUs per case, as upstream reserves.
"""

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

from evaluation.ahc_reporting import case_records


def run_candidate(request, scratch):
    import ray

    # Upstream's utils module starts a private Ray cluster when imported. The
    # sequential branch never submits a Ray task, so do not start one here.
    ray.is_initialized = lambda: True
    from examples.ahc.lib.code_language import CodeLanguage, JudgeVersion
    from examples.ahc.lib.data import load_local_problem
    from examples.ahc.lib.eval_task import load_cached_public_inputs, setup_cached_tester_dir
    from examples.ahc.lib.tool_wrappers import case_runner

    # Upstream creates one /tmp directory per case and never removes it. Keep
    # them inside this candidate's scratch directory, which is removed at exit.
    make_directory = tempfile.mkdtemp

    def scratch_directory(suffix=None, prefix=None, dir=None):
        return make_directory(suffix, prefix, str(scratch) if dir == "/tmp" else dir)

    tempfile.mkdtemp = scratch_directory
    name = request["problem"]
    problem = load_local_problem(name, False)[0]
    cases = case_runner.run_cases(
        inputs=load_cached_public_inputs(problem_id=name, lite_version=False),
        code=request["code"], code_language=CodeLanguage.CPP20, judge_version=JudgeVersion.V202301,
        time_limit=request["budget_s"], memory_limit=problem.constraints.memory_limit,
        problem_id=name, problem_type=problem.metadata.problem_type,
        tool_dir=Path(setup_cached_tester_dir(name, scratch)).resolve(),
        return_details=False, skip_local_visualization=True,
        num_workers=1,  # upstream's in-process loop, with its own early stop
        base_dir=scratch)
    return {"problem_id": name, "lite_version": False, "num_public_cases": len(cases),
            "case_results": case_records(cases)}


def main():
    request_path, result_path = Path(sys.argv[1]), Path(sys.argv[2])
    request = json.loads(request_path.read_text())
    os.environ["ALE_BENCH_CACHE"] = request["cache"]
    scratch = Path(request["scratch"])
    scratch.mkdir(parents=True, exist_ok=True)
    # Upstream also copies the problem's files into a default temporary
    # directory for every candidate and never removes it (0.5 MB each). Keep
    # that, and the compiler's temporary files, in the scratch removed below.
    os.environ["TMPDIR"] = tempfile.tempdir = str(scratch)
    try:
        result = json.dumps(run_candidate(request, scratch), allow_nan=False)
        temporary = result_path.with_name(result_path.name + ".tmp")
        temporary.write_text(result)
        temporary.replace(result_path)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
