"""Data-only transport for sandbox outputs; never unpickle remote data locally."""

import math
from copy import copy


def execute_without_scoring(problem, *args, **kwargs):
    """Use the existing execution path, intercepting its call to the scorer."""
    from problems.base import RewardResult

    execution_problem = copy(problem)
    output = None

    def capture_output(value, stdout):
        nonlocal output
        output = value
        return RewardResult(reward=problem.fail_score)

    execution_problem.score = capture_output
    result = execution_problem.compute_reward(*args, **kwargs)
    return result, output


def score_remote_execution(problem, execution, output):
    """Finish remotely executed candidates using the unchanged local scorer."""
    if not execution.ran:
        return execution
    scored = problem.score(output, execution.stdout)
    # Same engine bookkeeping as Problem.compute_reward, without another run.
    scored.parsed = True
    scored.ran = True
    scored.code = execution.code
    scored.metrics.update(execution.metrics)
    if not scored.stdout:
        scored.stdout = execution.stdout
    if not scored.valid and not scored.msg:
        scored.msg = "invalid"
    if not scored.valid and not scored.failure_kind:
        scored.failure_kind = "constraint"
    return scored


def encode_output(value):
    import numpy as np

    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else {"type": "float", "value": repr(value)}
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf":
            raise TypeError(f"Unsupported returned array dtype: {value.dtype}")
        return {"type": "array", "dtype": value.dtype.str,
                "shape": list(value.shape), "value": encode_output(value.tolist())}
    if isinstance(value, np.generic):
        if value.dtype.kind not in "biuf":
            raise TypeError(f"Unsupported returned scalar dtype: {value.dtype}")
        return {"type": "scalar", "dtype": value.dtype.str,
                "value": encode_output(value.item())}
    if type(value) is list:
        return [encode_output(item) for item in value]
    if type(value) is tuple:
        return {"type": "tuple", "value": [encode_output(item) for item in value]}
    if type(value) is dict:
        return {"type": "dict", "value": [[encode_output(k), encode_output(v)]
                                          for k, v in value.items()]}
    raise TypeError(f"Unsupported sandbox return type: {type(value).__name__}")


def decode_output(value):
    import numpy as np

    if isinstance(value, list):
        return [decode_output(item) for item in value]
    if not isinstance(value, dict):
        return value
    kind = value["type"]
    if kind == "float" and value["value"] in {"nan", "inf", "-inf"}:
        return float(value["value"])
    if kind == "tuple":
        return tuple(decode_output(item) for item in value["value"])
    if kind == "dict":
        return {decode_output(k): decode_output(v) for k, v in value["value"]}
    if kind in {"array", "scalar"}:
        dtype = np.dtype(value["dtype"])
        if dtype.kind not in "biuf":
            raise ValueError("Unsupported remote array dtype")
        array = np.asarray(decode_output(value["value"]), dtype=dtype)
        return array.reshape(value["shape"]) if kind == "array" else array[()]
    raise ValueError(f"Invalid sandbox output encoding: {kind}")
