"""Child-only Python environment selection for dedicated evaluators."""

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def resolve_evaluation_python(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("eval_python must be a non-empty Python executable path")
    # Resolving a venv's symlink to its base interpreter can bypass the venv.
    python = os.path.abspath(os.path.join(ROOT, os.path.expandvars(os.path.expanduser(value))))
    if not os.path.isfile(python) or not os.access(python, os.X_OK):
        raise FileNotFoundError(f"Evaluation Python is missing or not executable: {python}; set eval_python for this machine")
    return python


def evaluation_environment(python):
    environment = os.environ.copy()
    environment.pop("PYTHONHOME", None)
    environment.pop("PYTHONPATH", None)
    directory = os.path.dirname(python)
    environment["PATH"] = directory + os.pathsep + environment.get("PATH", "")
    environment["VIRTUAL_ENV"] = os.path.dirname(directory)
    return environment


def check_evaluation_environment(problem, python):
    if problem in {"ahc039", "ahc058"}:
        from evaluation.ahc import check_environment
        return check_environment(python, problem)
    from evaluation.sandbox import run_code

    python = resolve_evaluation_python(python)
    if problem == "denoising":
        imports = """import numpy, scipy, sklearn, graphtools, scprep, anndata, scanpy
import openproblems.data
openproblems.data.no_cleanup()
from molecular_cross_validation.mcv_sweep import poisson_nll_loss
from openproblems.data.pancreas import load_pancreas
from openproblems.tasks.denoising.datasets.utils import split_data
"""
    elif problem == "optical_fiber":
        imports = "from evaluation.optical_fiber import require_environment\nrequire_environment()\n"
    else:
        raise ValueError("Dedicated evaluation Python supports denoising and optical_fiber only")
    source = (
        f"import sys\nsys.path.insert(0, {str(ROOT)!r})\n" + imports
        + "\ndef check():\n    return {'python': sys.executable, 'prefix': sys.prefix}\n"
    )
    result = run_code(source, "check", 60, python_executable=python)
    if not result["ok"]:
        details = result.get("traceback") or result.get("stderr") or result.get("error")
        raise RuntimeError(f"{problem} evaluation environment check failed in {python}:\n{details}")
    return result["value"]
