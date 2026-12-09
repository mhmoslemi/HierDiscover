"""Read the official evaluator source without importing biology in the trainer."""

import ast
from pathlib import Path


_source = Path(__file__).with_name("utils.py").read_text()
_lines = _source.splitlines(keepends=True)
_functions = {
    node.name: "".join(_lines[node.lineno - 1:node.end_lineno])
    for node in ast.parse(_source).body if isinstance(node, ast.FunctionDef)
}

EVALUATE_MSE_FUNC = _functions["evaluate_mse"]
EVALUATE_POISSON_FUNC = _functions["evaluate_poisson"]
RUN_DENOISING_EVAL_FUNC = _functions["run_denoising_eval"]
RUN_DATASET_DENOISING_EVAL_FUNC = _functions["run_dataset_denoising_eval"]
MAGIC_FUNC = _functions["magic_denoise"]
