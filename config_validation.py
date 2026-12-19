"""Validation for the self-contained problem YAML presets."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from numbers import Real
from pathlib import Path
import re


HINGE_MODE = "hinge"
HINGE_MODES = (HINGE_MODE, "hinge2")
ADVANTAGE_MODES = ("entropic", *HINGE_MODES)
# puct_fixed keeps PUCT's scores and spreads each batch over families and seed lineages.
PARENT_SELECTION_MODES = ("puct", "uct", "puct_fixed")
AHC_PROBLEMS = frozenset({"ahc039", "ahc058"})
UPSTREAM_ARCHIVE_PROBLEMS = frozenset({"erdos", "ac2", "circle_packing", "optical_fiber", "denoising", "hadamard", "sums_diffs"}) | AHC_PROBLEMS
ROUTED_PROBLEMS = frozenset({"ac1", "ac2", "erdos", "circle_packing", "optical_fiber", "hadamard", "sums_diffs"})
WEIGHTED_EVALUATION_PROBLEMS = frozenset({"erdos"}) | AHC_PROBLEMS
SHARED_EVALUATION_PROBLEMS = frozenset({"ac1", "ac2", "hadamard", "sums_diffs"}) | WEIGHTED_EVALUATION_PROBLEMS
DEFAULT_EVAL_PROGRESS_INTERVAL_S = 120
DEFAULT_RESET_THRESHOLD = 4e-4
AC1_MAX_POINTS = 300_000
AC2_MAX_POINTS = 600_000
AC2_ARCHIVE_MAX_POINTS = 2_000_000


# These settings are consumed by the shared training, generation, search,
# runtimes. Every checked-in preset carries them so a
# selected YAML is self-contained, but that does not make problem-specific
# fields interchangeable.
COMMON_REQUIRED_KEYS = frozenset("""
problem target
fail_score coder_model_name backend load_in_4bit
lora_rank lora_alpha
lora_dropout target_modules
training_gpu_id available_gpu_ids reserve_last_gpu_for_evaluation
evaluation_gpu_id num_gpus gpu_ids sequential_generation
evaluation_shares_generation
generation_backend gen_micro_batch vllm_gpu_memory_utilization
vllm_enforce_eager vllm_enable_prefix_caching vllm_tensor_parallel_size
vllm_pipeline_parallel_size vllm_quantization
vllm_max_num_batched_tokens vllm_enable_expert_parallel vllm_sleep_level
vllm_staged_loading
num_steps groups_per_step group_size
num_seed_states learning_rate adam_beta1 adam_beta2 adam_epsilon weight_decay
kl_penalty_coef
logprob_chunk
puct_c max_buffer_size topk_children_per_parent
temperature top_p top_k
deterministic seed
sandbox_timeout_s reward_workers max_saved_construction
""".split())

COMMON_OPTIONAL_KEYS = frozenset({
    "evaluation",
    "hardware_profile",
    "coder_reasoning_effort",
    "max_seq_length", "max_new_tokens",  # Otherwise derived from the coder.
    "advantage_mode", "eval_progress_interval_s",
    "hinge2_kappa_above", "hinge2_kappa_below",
    "local_eval_workers",
    "fused_long_attention",
    "min_p", "uct", "parent_selection",
    "context_short",
    "reset", "reset_threshold",
})

CPU_PROBLEMS = frozenset({
    "circle_packing", "erdos", "ac1", "ac2", "denoising", "optical_fiber", "hadamard", "sums_diffs",
}) | AHC_PROBLEMS

PROBLEM_REQUIRED_KEYS = {
    "ahc039": frozenset({"problem_type", "budget_s", "eval_cpus", "eval_python"}),
    "ahc058": frozenset({"problem_type", "budget_s", "eval_cpus", "eval_python"}),
    "hadamard": frozenset({"eval_cpus"}),
    "sums_diffs": frozenset({"eval_cpus"}),
    "optical_fiber": frozenset({"eval_cpus"}),
    "circle_packing": frozenset({
        "num_circles", "eval_cpus",
    }),
    "erdos": frozenset({
        "budget_s", "eval_cpus",
    }),
    "ac1": frozenset({"problem_type", "budget_s", "eval_cpus"}),
    "ac2": frozenset({"problem_type", "budget_s", "eval_cpus"}),
    "denoising": frozenset({"eval_seed", "eval_cpus", "budget_s"}),
    "gpu_mode": frozenset({
        "problem_type", "gpu_type", "gpu_lease_timeout_s",
        "triton_version", "task_yaml", "lib_dir", "kernel_log_chars",
        "kernel_timeout_s", "seed_from_reference",
    }),
}

PROBLEM_OPTIONAL_KEYS = {
    "ahc039": frozenset({"target_print"}),
    "ahc058": frozenset({"target_print"}),
    "hadamard": frozenset({"target_print", "hadamard_failure_feedback", "hadamard_diverse_parents"}),
    "sums_diffs": frozenset({"target_print"}),
    "optical_fiber": frozenset({"eval_python"}),
    "circle_packing": frozenset({"budget_s", "degenerate_threshold"}),
    "erdos": frozenset({"target_print", "seed_min_points", "seed_max_points"}),
    "ac1": frozenset({"target_print", "ac1_start"}),
    "ac2": frozenset({"target_print", "ac2_prompt", "ac2_start"}),
    "denoising": frozenset({"eval_python", "dataset"}),
    "gpu_mode": frozenset({
        "kernel_lib_dir", "kernel_python", "mla_seed_runtime_us", "score_scale",
        "trimul_gpu_guard", "trimul_gpu_guard_terminate_after_checks", "trimul_gpu_guard_owned_roots",
    }),
}

# A present field from this table is invalid outside its owner set, even for a
# partial external config. This catches exactly the copy/paste failure that put
# num_circles in every preset.
EXCLUSIVE_KEY_OWNERS = {
    "hadamard_failure_feedback": frozenset({"hadamard"}),
    "hadamard_diverse_parents": frozenset({"hadamard"}),
    "ac1_start": frozenset({"ac1"}),
    "ac2_prompt": frozenset({"ac2"}),
    "ac2_start": frozenset({"ac2"}),
    "dataset": frozenset({"denoising"}),
    "num_circles": frozenset({"circle_packing"}),
    "degenerate_threshold": frozenset({"circle_packing"}),
    "eval_seed": frozenset({"denoising"}),
    "eval_python": frozenset({"denoising", "optical_fiber"}) | AHC_PROBLEMS,
    "seed_min_points": frozenset({"erdos"}),
    "seed_max_points": frozenset({"erdos"}),
    "budget_s": frozenset({"erdos", "ac1", "ac2", "circle_packing", "denoising"}) | AHC_PROBLEMS,
    "eval_cpus": CPU_PROBLEMS,
    "local_eval_workers": CPU_PROBLEMS,
    "problem_type": frozenset({"ac1", "ac2", "gpu_mode"}) | AHC_PROBLEMS,
    "score_scale": frozenset({"gpu_mode"}),
    "gpu_type": frozenset({"gpu_mode"}),
    "gpu_lease_timeout_s": frozenset({"gpu_mode"}),
    "triton_version": frozenset({"gpu_mode"}),
    "task_yaml": frozenset({"gpu_mode"}),
    "lib_dir": frozenset({"gpu_mode"}),
    "kernel_lib_dir": frozenset({"gpu_mode"}),
    "kernel_python": frozenset({"gpu_mode"}),
    "kernel_log_chars": frozenset({"gpu_mode"}),
    "kernel_timeout_s": frozenset({"gpu_mode"}),
    "trimul_gpu_guard": frozenset({"gpu_mode"}),
    "trimul_gpu_guard_terminate_after_checks": frozenset({"gpu_mode"}),
    "trimul_gpu_guard_owned_roots": frozenset({"gpu_mode"}),
    "seed_from_reference": frozenset({"gpu_mode"}),
    "mla_seed_runtime_us": frozenset({"gpu_mode"}),
}


def _label(source) -> str:
    return str(source) if source is not None else "configuration"


def _positive_number(data: Mapping, key: str, source) -> None:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, Real) or value <= 0:
        raise ValueError(f"{_label(source)}: {key} must be a positive number")


def _positive_int(data: Mapping, key: str, source) -> None:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{_label(source)}: {key} must be a positive integer")


def validate_reset_settings(data: Mapping, *, source=None) -> None:
    if "reset" in data and not isinstance(data["reset"], bool):
        raise ValueError(f"{_label(source)}: reset must be true or false")
    if "reset_threshold" in data:
        value = data["reset_threshold"]
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
            raise ValueError(f"{_label(source)}: reset_threshold must be finite and positive")


def validate_hinge2_kappas(data: Mapping, *, source=None) -> None:
    for key in ("hinge2_kappa_above", "hinge2_kappa_below"):
        if key in data:
            value = data[key]
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not isfinite(value) or value < 0):
                raise ValueError(f"{_label(source)}: {key} must be finite and nonnegative")


def normalize_evaluation(value):
    """Validate resource selection and canonicalize Slurm IDs from YAML/JSON."""
    if not isinstance(value, Mapping) or set(value) != {"local", "nibi", "vulcan"}:
        raise ValueError("evaluation must contain exactly local, nibi, and vulcan")
    if not isinstance(value["local"], bool):
        raise ValueError("evaluation.local must be true or false")
    result = {"local": value["local"]}
    for name in ("nibi", "vulcan"):
        jobs = value[name]
        if not isinstance(jobs, list) or any(
            isinstance(job, bool) or not isinstance(job, (int, str))
            or not str(job).isascii() or not str(job).isdigit() or int(job) <= 0
            for job in jobs
        ):
            raise ValueError(f"evaluation.{name} must be a list of positive numeric Slurm job IDs")
        result[name] = [str(int(job)) for job in jobs]
        if len(set(result[name])) != len(jobs):
            raise ValueError(f"evaluation.{name} must not contain duplicate job IDs")
    if not any(result.values()):
        raise ValueError("evaluation needs local: true or at least one Nibi/Vulcan job ID")
    return result


def validate_problem_config(
    data: Mapping, *, source: str | Path | None = None,
    require_complete: bool = True,
) -> None:
    """Raise ValueError when a problem configuration violates its contract."""
    if not isinstance(data, Mapping) or not data:
        raise ValueError(f"{_label(source)}: config must be a non-empty mapping")

    problem = str(data.get("problem", "")).strip().lower()
    if problem not in PROBLEM_REQUIRED_KEYS:
        raise ValueError(
            f"{_label(source)}: problem must be one of "
            f"{sorted(PROBLEM_REQUIRED_KEYS)}, got {problem!r}"
        )

    for key, owners in EXCLUSIVE_KEY_OWNERS.items():
        if key in data and problem not in owners:
            raise ValueError(
                f"{_label(source)}: {key} is not valid for problem={problem}"
            )

    if "hadamard_failure_feedback" in data and not isinstance(data["hadamard_failure_feedback"], bool):
        raise ValueError("hadamard_failure_feedback must be true or false")
    for key in ("ac1_start", "ac2_start"):
        if data.get(key, "fft") not in ("ttt", "fft"):
            raise ValueError(f"{_label(source)}: {key} must be ttt or fft")
    if "ac2_prompt" in data:
        # The name of a prompt file in prompts/task, without ".py".
        name = data["ac2_prompt"]
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name)
                or not (Path(__file__).parent / "prompts" / "task" / f"{name}.py").is_file()):
            raise ValueError(f"{_label(source)}: ac2_prompt must name a file in prompts/task, without .py")
    if "hadamard_diverse_parents" in data:
        count = data["hadamard_diverse_parents"]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("hadamard_diverse_parents must be a nonnegative integer")
        if "groups_per_step" in data and count >= data["groups_per_step"]:
            raise ValueError("hadamard_diverse_parents must leave at least one regular parent")

    required = COMMON_REQUIRED_KEYS | PROBLEM_REQUIRED_KEYS[problem]
    allowed = required | COMMON_OPTIONAL_KEYS | PROBLEM_OPTIONAL_KEYS[problem]
    if require_complete:
        missing = required - set(data)
        if missing:
            raise ValueError(
                f"{_label(source)}: missing required keys: {sorted(missing)}"
            )
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(
            f"{_label(source)}: unknown or misplaced keys: {sorted(unknown)}"
        )

    if "hardware_profile" in data:
        from runtime.hardware_profiles import hardware_profile
        hardware_profile(data["hardware_profile"])
    if problem in ({"ac1", "ac2"} | AHC_PROBLEMS) and data.get("problem_type") != problem:
        raise ValueError(
            f"{_label(source)}: {problem} requires problem_type={problem}"
        )
    if "trimul_gpu_guard" in data and (
            data.get("problem_type") != "trimul" or
            (not isinstance(data["trimul_gpu_guard"], bool) and data["trimul_gpu_guard"] != "monitor")):
        raise ValueError(f"{_label(source)}: trimul_gpu_guard must be true, false or monitor for trimul")
    if any(key in data for key in ("trimul_gpu_guard_terminate_after_checks", "trimul_gpu_guard_owned_roots")):
        from runtime.gpu_cleanup import cleanup_settings
        if data.get("problem_type") != "trimul":
            raise ValueError(f"{_label(source)}: trimul_gpu_guard cleanup settings require trimul")
        cleanup_settings(data)
    if problem == "gpu_mode" and data.get("problem_type") not in {
        "trimul", "mla_decode_nvidia",
    }:
        raise ValueError(
            f"{_label(source)}: unsupported gpu_mode problem_type "
            f"{data.get('problem_type')!r}"
        )
    if (problem == "gpu_mode"
            and data.get("problem_type") == "mla_decode_nvidia"
            and "mla_seed_runtime_us" not in data):
        raise ValueError(
            f"{_label(source)}: mla_decode_nvidia requires the explicit "
            "mla_seed_runtime_us key (use null until measured on gpu_type)"
        )

    for key in ("num_steps", "groups_per_step", "group_size",
                "num_seed_states", "seed_min_points", "seed_max_points",
                "max_new_tokens", "max_seq_length"):
        if key in data:
            _positive_int(data, key, source)
    if (problem == "erdos"
            and data.get("seed_min_points", 40) > data.get("seed_max_points", 99)):
        raise ValueError(
            f"{_label(source)}: seed_min_points must be <= seed_max_points")
    if "parent_selection" in data:
        mode = data["parent_selection"]
        if not isinstance(mode, str) or mode.lower() not in PARENT_SELECTION_MODES:
            raise ValueError(
                f"{_label(source)}: parent_selection must be one of {PARENT_SELECTION_MODES}")
    if "top_k" in data:
        value = data["top_k"]
        if isinstance(value, bool) or not isinstance(value, int) or value != 0:
            raise ValueError(f"{_label(source)}: top_k must be 0 because top-k filtering is disabled project-wide")
    if "min_p" in data:
        value = data["min_p"]
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not 0.0 <= float(value) <= 1.0):
            raise ValueError(f"{_label(source)}: min_p must be in [0, 1]")
    if ("advantage_mode" in data
            and data["advantage_mode"] not in ADVANTAGE_MODES):
        raise ValueError(
            f"{_label(source)}: advantage_mode must be one of {ADVANTAGE_MODES}")
    validate_hinge2_kappas(data, source=source)
    validate_reset_settings(data, source=source)
    if problem in {"hadamard", "sums_diffs"} and data.get("fail_score", 0.0) != 0.0:
        raise ValueError(f"{_label(source)}: {problem} requires fail_score=0")
    if "eval_cpus" in data:
        _positive_int(data, "eval_cpus", source)
    if "eval_python" in data and (
        not isinstance(data["eval_python"], str) or not data["eval_python"].strip()
    ):
        raise ValueError(f"{_label(source)}: eval_python must be a non-empty Python executable path")
    if "dataset" in data and data["dataset"] not in ("ttt", "pbmc", "tabula"):
        raise ValueError(f"{_label(source)}: dataset must be ttt, pbmc, or tabula")
    if "local_eval_workers" in data:
        _positive_int(data, "local_eval_workers", source)
    if "evaluation" in data:
        resources = normalize_evaluation(data["evaluation"])
        if problem in AHC_PROBLEMS and (resources["nibi"] or resources["vulcan"]):
            raise ValueError("AHC currently requires local evaluation with env_cpp; Nibi/Vulcan are not configured for its C++ toolchain")
        if problem not in ROUTED_PROBLEMS and not (
            problem in ({"denoising"} | AHC_PROBLEMS) and not resources["nibi"] and not resources["vulcan"]
        ):
            raise ValueError(f"evaluation resource selection supports {sorted(ROUTED_PROBLEMS)}")
    if "eval_progress_interval_s" in data:
        value = data["eval_progress_interval_s"]
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
            raise ValueError(f"{_label(source)}: eval_progress_interval_s must be finite and positive")
    if "num_circles" in data:
        _positive_int(data, "num_circles", source)
    for key in ("sandbox_timeout_s", "budget_s", "score_scale",
                "kernel_timeout_s"):
        if key in data:
            _positive_number(data, key, source)

    if "top_p" in data and not 0 < float(data["top_p"]) <= 1:
        raise ValueError(f"{_label(source)}: top_p must be in (0, 1]")
    if ("coder_reasoning_effort" in data
            and str(data["coder_reasoning_effort"]).lower()
            not in {"low", "medium", "high", "xhigh"}):
        raise ValueError(
            f"{_label(source)}: coder_reasoning_effort must be low, medium, "
            "high, or xhigh")
    if "vllm_sleep_level" in data and int(data["vllm_sleep_level"]) not in (1, 2):
        raise ValueError(f"{_label(source)}: vllm_sleep_level must be 1 or 2")
    if "vllm_staged_loading" in data and not isinstance(data["vllm_staged_loading"], bool):
        raise ValueError(f"{_label(source)}: vllm_staged_loading must be true or false")
    for key in ("adam_beta1", "adam_beta2"):
        if key in data and not 0 <= float(data[key]) < 1:
            raise ValueError(f"{_label(source)}: {key} must be in [0, 1)")
    if "adam_epsilon" in data:
        _positive_number(data, "adam_epsilon", source)
    if "weight_decay" in data and float(data["weight_decay"]) < 0:
        raise ValueError(f"{_label(source)}: weight_decay must be >= 0")
    if "uct" in data and not isinstance(data["uct"], bool):
        raise ValueError(f"{_label(source)}: uct must be true or false")
    if "context_short" in data and not isinstance(data["context_short"], bool):
        raise ValueError(f"{_label(source)}: context_short must be true or false")
    if "reward_workers" in data and int(data["reward_workers"]) < 0:
        raise ValueError(f"{_label(source)}: reward_workers must be >= 0")
    if (problem == "gpu_mode" and data.get("problem_type") != "trimul"
            and data.get("reward_workers") != 1):
        raise ValueError(
            f"{_label(source)}: gpu_mode requires reward_workers=1"
        )
    if problem in {"erdos", "ac1", "ac2", "denoising"} and all(
        key in data for key in ("budget_s", "sandbox_timeout_s")
    ) and float(data["sandbox_timeout_s"]) <= float(data["budget_s"]):
        raise ValueError(
            f"{_label(source)}: sandbox_timeout_s must exceed budget_s so "
            "the candidate can return its best result before the hard timeout"
        )
    if problem == "gpu_mode" and not str(data.get("gpu_type", "")).strip():
        raise ValueError(f"{_label(source)}: gpu_mode requires gpu_type")
