"""CLI/YAML/resume resolution, validation, and automatic resource placement."""

import argparse
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import yaml
from config_validation import (
    ADVANTAGE_MODES,
    DEFAULT_EVAL_PROGRESS_INTERVAL_S,
    DEFAULT_RESET_THRESHOLD,
    PARENT_SELECTION_MODES,
    ROUTED_PROBLEMS,
    UPSTREAM_ARCHIVE_PROBLEMS,
    validate_hinge2_kappas,
    validate_problem_config,
    validate_reset_settings,
)
from runtime.hardware_profiles import (
    HOPPER_GPU_MEMORY_GIB, generation_cpu_ids, hardware_profile, local_checkpoint,
    restore_hardware_settings,
)

from prompts.base import UPSTREAM_COMMIT
from models.coder_profiles import (
    PACKED_GPT_OSS_PROFILES, _apply_coder_model_profile, _model_basename,
    _resolve_coder_token_limits,
)


def _normalize_saved_advantage_config(saved):
    """Normalize and validate the saved advantage mode."""
    saved = dict(saved)
    mode = str(saved.get("advantage_mode") or "entropic").lower()
    if mode not in ADVANTAGE_MODES:
        raise ValueError(
            'saved run uses an unsupported training objective. '
            f'Choose a run that used one of {ADVANTAGE_MODES}.')
    saved["advantage_mode"] = mode
    return saved


def _resolve_policy_options(merged):
    """Match coder sampling to the likelihood used by importance sampling."""
    kl_coef = float(merged["kl_penalty_coef"])
    if not math.isfinite(kl_coef) or kl_coef < 0.0:
        raise ValueError("kl_penalty_coef must be finite and nonnegative")
    merged["kl_penalty_coef"] = kl_coef
    if float(merged["temperature"]) != 1.0 or float(merged["top_p"]) != 1.0:
        print("[config] full-policy training sets temperature=1 "
              "and top_p=1 to match its policy likelihood")
    merged["temperature"] = 1.0
    merged["top_p"] = 1.0
    merged["sampling_top_k"] = 0
    merged["sampling_min_p"] = 0.0


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="TTT-Discover multi-problem runner")
    # Problem selection
    p.add_argument("--problem", default=None,
                   help="Problem name. Loads configs/<problem>.yaml unless --config "
                        "is given. Defaults to erdos. "
                        "One of: circle_packing, "
                        "erdos, ac1, ac2, ahc039, ahc058, denoising, optical_fiber, hadamard, sums_diffs, gpu_mode.")
    p.add_argument("--config", default=None, help="Explicit path to a YAML config (overrides the --problem lookup).")
    p.add_argument("--hardware-profile", type=hardware_profile, default=None,
                   metavar="{RTX6000,B200_full_ram,B300_full_ram,H100,H200}",
                   help="Override the YAML hardware profile for this launch. "
                        "B300 and B300_full_ram use B200_full_ram behavior.")
    p.add_argument("--resume", "--resume-from", dest="resume", default=None,
                   metavar="RUN_DIR",
                   help="Continue an existing run directory from its latest "
                        "completed checkpoint.")
    p.add_argument("--finish-pending-step", action="store_true",
                   help="With --resume, reuse a fully generated and evaluated pending "
                        "batch, finish its training checkpoint, then resume the next step.")
    p.add_argument("--resume-pending-evaluations", action="store_true",
                   help="Reuse generated local denoising rollouts and saved results; finish missing evaluations, train, then continue with the launch YAML's batch size.")
    p.add_argument("--gpu-type", default=None,
                   help="Target hardware for a kernel problem: L40S, A100, H100, "
                        "H200, ... Sets the prompt's arch notes and rules line, "
                        "and scales target/score_scale from the H100 defaults.")
    p.add_argument("--kernel-gpu-id", type=int, default=None,
                   help="Physical device the kernel benchmark owns, exclusively.")
    p.add_argument("--kernel-timeout-s", type=float, default=None)
    p.add_argument("--trimul-gpu-guard", choices=("monitor", "exclusive"), default=None,
                   help="Select NVML contention retries or require NVIDIA exclusive mode for this launch.")
    p.add_argument("--kernel-python", default=None,
                   help="Python executable for the GPU benchmark evaluator.")
    p.add_argument("--eval-python", default=None,
                   help="Python executable for local denoising, optical or AHC evaluation; launch-scoped, including resume.")
    p.add_argument("--problem-type", default=None,
                   help="Sub-type for multi-mode problems (ac1/ac2, trimul/mla_decode_nvidia).")

    # CLI overrides — all default None so we can tell 'not given' from 'given'.
    p.add_argument(
        "--backend", choices=["auto", "unsloth", "hf", "vllm"], default=None,
        help="Training backend. 'vllm' is shorthand for HF+PEFT training plus "
             "vLLM rollout generation (vLLM itself does not backpropagate).")
    p.add_argument(
        "--fused-long-attention", action="store_const", const=True,
        default=None,
        help="Use exact fused causal SDPA for eligible unpadded long training "
             "sequences, with the existing exact blockwise attention as the "
             "automatic fallback. Without this flag attention is unchanged.")
    p.add_argument(
        "--no-train", action="store_const", const=True, default=None,
        help="Run rollout, evaluation, and search/archive updates but "
             "skip training-only logprob scoring, backward passes, and "
             "optimizer updates entirely.")
    p.add_argument("--generation-backend", choices=["hf", "vllm"], default=None,
                   help="Engine used by generation workers. Independent of the "
                        "differentiable training backend.")
    p.add_argument(
        "--coder-model-name", default=None,
        help="GPT-OSS checkpoint name or local path for generation and LoRA training.")
    p.add_argument("--load-in-4bit", action="store_const", const=True, default=None)
    p.add_argument("--max-seq-length", type=int, default=None)
    p.add_argument("--context-short", action=argparse.BooleanOptionalAction, default=None,
                   help="Use TTT's 32k two-phase completion and forced final answer.")
    p.add_argument("--lora-rank", type=int, default=None)
    p.add_argument("--lora-alpha", type=int, default=None)
    p.add_argument("--lora-dropout", type=float, default=None)
    p.add_argument("--num-circles", type=int, default=None)
    p.add_argument("--target", type=float, default=None)
    p.add_argument("--sandbox-timeout-s", type=float, default=None)
    p.add_argument("--evaluation-backend", choices=("local", "nibi", "vulcan", "shared"), default=None)
    p.add_argument("--local-eval-workers", type=int, default=None,
                   help="Launch-scoped local worker limit, overriding the YAML including on resume.")
    p.add_argument("--shared-eval-socket", default=None, metavar="PATH",
                   help="Unix socket for --evaluation-backend shared. Launch-scoped; "
                        "never inherited when resuming a standalone run.")
    p.add_argument("--nibi-host", default=None, help="SSH alias on the training host")
    p.add_argument("--nibi-python", default=None)
    p.add_argument("--nibi-root", default=None, help="Shared absolute scratch directory on the evaluation cluster")
    p.add_argument("--nibi-jobs", default=None, help="Comma-separated existing Slurm allocation IDs")
    p.add_argument("--vulcan-host", default=None)
    p.add_argument("--vulcan-python", default=None)
    p.add_argument("--vulcan-root", default=None)
    p.add_argument("--vulcan-jobs", default=None)
    p.add_argument("--nibi-memory-mb", "--vulcan-memory-mb", type=int, default=None, help="Memory per evaluation in MiB (default 20480 for Nibi, including resumes; 2048 for Vulcan)")
    p.add_argument("--nibi-outage-s", "--vulcan-outage-s", type=float, default=None, help="Repeat outage warnings at this interval while reconnecting (default 300s; does not stop training)")
    p.add_argument("--num-steps", type=int, default=None, help="Number of TTT-Discover steps (paper: 50)")
    p.add_argument("--groups-per-step", type=int, default=None, help='Parent states per step.')
    p.add_argument("--group-size", type=int, default=None, help='Rollouts per parent group.')
    p.add_argument("--num-seed-states", type=int, default=None)
    p.add_argument("--parent-selection", choices=PARENT_SELECTION_MODES, default=None,
                   help="Parent picker for a new run: puct, uct, or puct_fixed (PUCT scores, "
                        "batch spread over families and seed lineages).")
    p.add_argument("--uct", dest="parent_selection", action="store_const",
                   const="uct", default=None,
                   help="Compatibility alias for --parent-selection uct.")
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--adam-beta1", type=float, default=None)
    p.add_argument("--adam-beta2", type=float, default=None)
    p.add_argument("--adam-epsilon", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--kl-penalty-coef", type=float, default=None)
    p.add_argument("--advantage-mode", type=str.lower,
                   choices=list(ADVANTAGE_MODES), default=None,
                   help="Rollout advantage and policy loss. Hinge modes adjust sibling "
                        "advantages against the best reward from completed steps.")
    p.add_argument("--hinge2-kappa-above", type=float, default=None,
                   help="Hinge2 strength above the frontier (default 0.25).")
    p.add_argument("--hinge2-kappa-below", type=float, default=None,
                   help="Hinge2 damping strength below the frontier (default 1.0).")
    p.add_argument("--logprob-chunk", type=int, default=None,
                   help="Slice compute_token_logprobs over response positions "
                        "into chunks of at most this many tokens, bounding the "
                        "float32 log_softmax spike. Exact (no precision loss). "
                        "0 = single shot. Bounds projection memory on "
                        "large-vocabulary models.")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--deterministic", dest="deterministic",
                   action="store_const", const=True, default=None,
                   help="Seed every generation stream from --seed so runs are "
                        "reproducible. Off by default.")
    p.add_argument("--no-deterministic", dest="deterministic",
                   action="store_const", const=False,
                   help="Force determinism off, overriding the YAML.")
    p.add_argument("--max-saved-construction", type=int, default=None,
                   help="Max construction length stored per rollout meta. "
                        "0 disables saving it.")
    p.add_argument("--reward-workers", type=int, default=None,
                   help="Concurrent sandbox processes per CPU for isolated tasks "
                        "(must be >= 1). Use 1 when the reward is a measured runtime.")
    p.add_argument("--eval-cpus", type=int, default=None,
                   help="CPU threads per evaluation for AC1, AC2, and Erdős. "
                        "Other CPU tasks use one logical CPU per candidate.")
    p.add_argument("--training-gpu-id", type=int, default=None,
                   help="Assert the training id derived from AVAILABLE_GPUS.")
    p.add_argument("--available-gpu-ids", type=str, default=None,
                   help="Legacy direct-Python fallback when AVAILABLE_GPUS is "
                        "unset; run.sh's AVAILABLE_GPUS is authoritative.")
    p.add_argument("--reserve-last-gpu-for-evaluation",
                   dest="reserve_last_gpu_for_evaluation",
                   action="store_const", const=True, default=None,
                   help="Compatibility flag; gpu_mode reservation is derived "
                        "from AVAILABLE_GPUS.")
    p.add_argument("--no-reserve-last-gpu-for-evaluation",
                   dest="reserve_last_gpu_for_evaluation",
                   action="store_const", const=False)
    p.add_argument("--evaluation-gpu-id", type=int, default=None,
                   help="Assert the evaluation id derived from AVAILABLE_GPUS.")
    p.add_argument("--num-gpus", type=int, default=None,
                   help="Assert the generation GPU count derived from "
                        "AVAILABLE_GPUS.")
    p.add_argument("--gpu-ids", type=str, default=None,
                   help="Assert the generation group derived from "
                        "AVAILABLE_GPUS.")
    p.add_argument("--gen-micro-batch", type=int, default=None,
                   help="Max sequences each GPU holds per generate() call. The "
                        "worker loops in chunks of this size until the group's "
                        "rollouts are done, so group_size can be anything while "
                        "per-GPU KV memory stays bounded by this. With vLLM this "
                        "sets max_num_seqs. 0 lets the backend choose.")
    p.add_argument("--reload-coder-between-phases", action="store_const", const=True, default=None,
                   help="Release coder vLLM engines instead of keeping host-RAM weight backups; "
                        "reload the base model and current LoRA adapter for the next generation phase.")
    p.add_argument("--trainer-offload-dir", type=str, default=None,
                   help="Park ordinary frozen trainer weights on disk during generation; "
                        "only adapters/optimizer stay in RAM. Use a disk filesystem, not tmpfs.")
    p.add_argument("--vllm-gpu-memory-utilization", type=float, default=None,
                   help="Fraction of each generation GPU reserved by vLLM's "
                        "weights and KV cache (default: 0.9).")
    p.add_argument("--vllm-enforce-eager", dest="vllm_enforce_eager",
                   action="store_const", const=True, default=None,
                   help="Disable CUDA graphs in vLLM.")
    p.add_argument("--no-vllm-enforce-eager", dest="vllm_enforce_eager", action="store_const", const=False)
    p.add_argument("--vllm-prefix-caching", dest="vllm_enable_prefix_caching",
                   action="store_const", const=True, default=None)
    p.add_argument("--no-vllm-prefix-caching", dest="vllm_enable_prefix_caching", action="store_const", const=False)
    p.add_argument("--vllm-tensor-parallel-size", type=int, default=None)
    p.add_argument("--vllm-pipeline-parallel-size", type=int, default=None)
    p.add_argument("--vllm-quantization", type=str, default=None,
                   help="Explicit vLLM quantizer; omit/auto for checkpoint-native.")
    p.add_argument("--vllm-max-num-batched-tokens", type=int, default=None)
    p.add_argument("--vllm-enable-expert-parallel",
                   dest="vllm_enable_expert_parallel",
                   action="store_const", const=True, default=None)
    p.add_argument("--no-vllm-enable-expert-parallel",
                   dest="vllm_enable_expert_parallel",
                   action="store_const", const=False)


    return p


_CLI_TO_CFG = {"lr": "learning_rate"}


def _parse_gpu_ids(value) -> list:
    """Parse and validate the physical GPU list without importing CUDA."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        parts = [part.strip() for part in str(value).split(",") if part.strip()]
    try:
        ids = [int(part) for part in parts]
    except ValueError as exc:
        raise ValueError(f"gpu_ids must be comma-separated integers: {value!r}") from exc
    if any(gpu_id < 0 for gpu_id in ids):
        raise ValueError("gpu_ids must be non-negative")
    if len(set(ids)) != len(ids):
        raise ValueError("gpu_ids must not contain duplicates")
    return ids


def _resolve_training_backend(backend, model_name):
    """Select the training loader from the checkpoint when backend is auto.

    GPT-OSS needs Unsloth for its packed/split expert layouts. All other
    checkpoints keep the established HF path. An explicit backend remains an
    override, except that an incompatible GPT-OSS BNB/HF pairing is corrected.
    """
    resolved = str(backend).strip().lower()
    checkpoint = str(model_name).strip().lower()
    if resolved == "auto":
        return "unsloth" if "gpt-oss" in checkpoint else "hf"
    requires_unsloth = ("gpt-oss" in checkpoint and "unsloth-bnb-4bit" in checkpoint)
    if requires_unsloth and resolved in ("auto", "hf"):
        return "unsloth"
    return resolved


def _resolve_training_memory_budgets(training_gpu_ids, memory, *, max_fraction=0.90):
    """Reserve host/runtime headroom and cap checkpoint placement per card."""
    if not memory or any(gpu_id not in memory for gpu_id in training_gpu_ids):
        return []
    budgets = []
    for gpu_id in training_gpu_ids:
        gpu = memory[gpu_id]
        # Keep at least 6 GiB outside Accelerate's weight placement for CUDA,
        # activations, temporary quantization buffers, and LoRA optimizer state.
        usable = min(float(gpu.total_gib) * float(max_fraction), float(gpu.free_gib) - 6.0)
        budgets.append(round(max(1.0, usable), 1))
    return budgets


def _validate_known_training_capacity(model_name, budgets, *, replicated=False):
    """Fail before loading a known giant checkpoint that cannot fit at all."""
    if not budgets:
        return
    name = str(model_name).lower()
    required_gib = None
    precision = ""
    if "gpt-oss-120b" in name and "bnb-4bit" in name:
        required_gib, precision = 61.0, "trainable 4-bit"
    elif "gpt-oss-20b" in name and "bnb-4bit" in name:
        required_gib, precision = 14.0, "trainable 4-bit"
    elif "gpt-oss-120b" in name:
        required_gib, precision = 65.0, "packed MXFP4 LoRA"
    available_gib = min(budgets) if replicated else sum(budgets)
    if required_gib is not None and available_gib < required_gib:
        placement = "on every replica GPU" if replicated else "in aggregate"
        remedy = (
            "Use larger cards or a smaller trainable checkpoint."
            if replicated else
            "Add GPUs or use a smaller trainable checkpoint."
        )
        raise ValueError(
            f"{model_name} needs about {required_gib:.0f} GiB for "
            f"{precision}, but the selected training GPUs provide only "
            f"{available_gib:.1f} GiB of safe placement budget {placement} "
            f"{budgets}. {remedy}")


def load_config():
    """
    Load one complete problem YAML, then overlay resume state and explicit CLI.

    Returns (cfg, merged) where:
      cfg    is the attribute-style view of the fully merged YAML, and
      merged is the full dict (including problem-only keys like num_circles,
             problem_type, budget_s, score_scale, gpu_type, task_yaml, lib_dir),
             which is what the problem registry consumes.
    """
    parser = _build_arg_parser()
    args = parser.parse_args()
    if args.resume_pending_evaluations:
        args.finish_pending_step = True
    if args.finish_pending_step and args.resume is None:
        parser.error("--finish-pending-step requires --resume")

    # Read the saved run identity early enough to select its YAML. New runs
    # persist the complete merged config; older ones can recover standard
    # problem YAMLs by name.
    resume_dir = None
    saved = {}
    if args.resume is not None:
        resume_dir = Path(args.resume).expanduser().resolve()
        if not resume_dir.is_dir():
            raise FileNotFoundError(f"--resume directory not found: {resume_dir}")
        saved_config_path = resume_dir / "config.json"
        if not saved_config_path.is_file():
            raise FileNotFoundError(f"--resume directory has no config.json: {resume_dir}")
        saved = _normalize_saved_advantage_config(json.loads(saved_config_path.read_text()))
        if str(saved.get("problem_type", saved.get("problem", ""))).lower() == "ac1":
            reward_version = saved.get("ac1_reward_version")
            if (reward_version != 1 and True):
                raise ValueError(
                    f"{saved_config_path}: incompatible AC1 reward scale; archive, frontier, and "
                    "training state cannot mix reward units. Resume on the original revision "
                    "or start a fresh run with the upstream reciprocal reward.")

    # The launcher defaults to erdos. Direct Python calls use the same selection
    # when neither --config nor --problem is provided.
    problem_name = (saved.get("problem") if saved else (args.problem if args.problem is not None else "erdos"))

    # 1) Complete, self-contained problem YAML.
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    cfg_path = args.config
    if cfg_path is None and saved.get("problem_type"):
        typed = config_dir / f"{problem_name}_{saved['problem_type']}.yaml"
        if typed.exists():
            cfg_path = str(typed)
    cfg_path = cfg_path or str(config_dir / f"{problem_name}.yaml")
    # TriMul intentionally restarts its trainer after GPU evaluation. Keep the
    # launch's YAML across those processes so an edit cannot invalidate the
    # evaluated rollout batch before its policy update.
    snapshot_name = os.environ.get("TTT_SUPERVISOR_CONFIG_SNAPSHOT")
    snapshot = Path(snapshot_name) if snapshot_name else None
    from_snapshot = snapshot is not None and snapshot.is_file()
    yaml_path = snapshot if from_snapshot else Path(cfg_path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"complete problem config not found: {cfg_path}")
    yaml_source = yaml_path.read_bytes()
    ydict = yaml.safe_load(yaml_source) or {}
    if not isinstance(ydict, dict) or not ydict:
        raise ValueError(f"problem config must be a non-empty mapping: {cfg_path}")
    validate_problem_config(
        ydict,
        source=cfg_path,
        require_complete=(Path(cfg_path).expanduser().resolve().parent == config_dir.resolve()),
    )
    if snapshot is not None and not from_snapshot:
        from experiment_io import _atomic_write_bytes
        _atomic_write_bytes(snapshot, yaml_source)
    merged = dict(ydict)
    merged.setdefault("context_short", False)
    merged.setdefault("reset", False)
    merged.setdefault("reset_threshold", DEFAULT_RESET_THRESHOLD)
    # Automatic model profiles provide defaults only. Track every value that
    # came from an operator-controlled source so a profile cannot silently
    # replace it later. Explicit CLI values remain stronger than YAML, and a
    # resumed run's saved configuration remains stronger than a fresh profile.
    profile_explicit_keys = set(ydict)
    print(f"[config] reusing launch YAML snapshot of {cfg_path}" if from_snapshot
          else f"[config] loaded {cfg_path}")

    # The registry routing key is the YAML's `problem` field when present
    # (this lets e.g. configs/gpu_mode_trimul.yaml declare `problem: gpu_mode`
    # while --problem just selects the file). With no YAML, --problem is the key.
    merged["problem"] = ydict.get("problem", problem_name)
    if merged["problem"] == "denoising":
        dataset = ydict.get("dataset", saved.get("dataset", "ttt"))
        if saved and dataset != saved.get("dataset", "ttt"):
            raise ValueError(
                "Cannot change the denoising dataset on resume: saved rewards and "
                "search statistics belong to a different dataset. Start a new run.")
        merged["dataset"] = dataset

    # 2) Overlay recognized settings from the saved run.
    if saved:
        # Older runs stored the effective rollout base under model_name.
        saved_coder = saved.pop("model_name", None) or saved.get("coder_model_name")
        if not _model_basename(saved_coder).startswith("gpt-oss-"):
            raise ValueError("--resume requires a saved GPT-OSS checkpoint. Start a fresh run with GPT-OSS.")
        saved_trainer = saved.pop("training_model_name", None)
        saved.pop("coder_training_model_name", None)
        if saved_trainer and saved_trainer != saved_coder:
            raise ValueError("--resume requires a LoRA trained on the saved coder checkpoint")
        saved["coder_model_name"] = saved_coder
        resume_keys = set(merged) | {
            _CLI_TO_CFG.get(action.dest, action.dest) for action in parser._actions
        } | {
            "gpt_oss_shared_lora", "ac1_reward_version", "ac1_archive_seed",
            "ac1_ttt_rollouts", "rollout_prompt_revision", "evaluation_remotes",
            "trimul_reward_points", "erdos_reward_anchors",
            "hadamard_failure_feedback", "hadamard_diverse_parents", "ac2_prompt", "ac2_start",
        }
        saved_options = {key: value for key, value in saved.items() if key in resume_keys}
        profile_explicit_keys.update(saved_options)
        merged.update(saved_options)
        merged["context_short"] = saved.get("context_short", False)
        merged["reset"] = saved.get("reset", False)
        merged["reset_threshold"] = saved.get("reset_threshold", DEFAULT_RESET_THRESHOLD)
        if merged.get("problem") == "hadamard":
            for key, default in (("hadamard_failure_feedback", False), ("hadamard_diverse_parents", 0)):
                if key in ydict and ydict[key] != saved.get(key, default):
                    raise ValueError(f"{key} differs from the saved run; start a fresh Hadamard experiment")
                merged[key] = saved.get(key, default)
        if merged.get("problem") == "ac2":
            # A resumed run keeps its own prompt file and starting program,
            # whatever the YAML says now.
            for key in ("ac2_prompt", "ac2_start"):
                merged.pop(key, None)
                if key in saved:
                    merged[key] = saved[key]
        # Older checkpoints must not inherit a new preset's seed resolutions.
        if merged.get("problem") == "erdos":
            merged["seed_min_points"] = saved.get("seed_min_points", 40)
            merged["seed_max_points"] = saved.get("seed_max_points", 99)
        # A changed rollout budget restarts the unfinished step; saved
        # policy/optimizer/search state still comes from the last checkpoint.
        from experiment_io import ROLLOUT_CONFIG_KEYS
        for key in ROLLOUT_CONFIG_KEYS:
            if key in ydict and not args.finish_pending_step:
                merged[key] = ydict[key]
        # AHC's display reference can change without altering its prompt or reward.
        if merged.get("problem") in {"ahc039", "ahc058"} and "target_print" in ydict:
            merged["target_print"] = ydict["target_print"]
        # Evaluation resources follow the current launch, including on resume.
        for key in ("budget_s", "sandbox_timeout_s", "eval_cpus", "kernel_python"):
            if key in ydict and (not args.finish_pending_step or args.resume_pending_evaluations):
                merged[key] = ydict[key]
        # An isolated launch preset specifies workers per CPU, including on resume.
        if "reward_workers" in ydict:
            merged["reward_workers"] = ydict["reward_workers"]
        # A new YAML selector must not switch an old resumed run's search.
        from search.sampler import parent_selection_mode
        merged["parent_selection"] = parent_selection_mode(saved)
        print(f"[config] resuming saved configuration from "
              f"{resume_dir / 'config.json'}; launch YAML rollout counts, "
              "and evaluation resources override saved values")

    restore_hardware_settings(merged, ydict, saved, profile_override=args.hardware_profile)

    # 3) CLI overlay (only explicitly-provided values)
    skip = {"problem", "config", "problem_type", "resume", "hardware_profile", "finish_pending_step", "resume_pending_evaluations"}
    for arg_name, value in vars(args).items():
        if arg_name in skip or value is None:
            continue
        key = _CLI_TO_CFG.get(arg_name, arg_name)
        merged[key] = value
        if value != parser.get_default(arg_name):
            profile_explicit_keys.add(key)
    if merged["problem"] in {"denoising", "optical_fiber", "ahc039", "ahc058"}:
        # This machine's path must never come from a previous run's host.
        merged.pop("eval_python", None)
        eval_python = args.eval_python if args.eval_python is not None else ydict.get("eval_python")
        if eval_python is not None:
            if not isinstance(eval_python, str) or not eval_python.strip():
                raise ValueError("eval_python must be a non-empty Python executable path")
            merged["eval_python"] = eval_python
    elif args.eval_python is not None:
        raise ValueError("--eval-python supports denoising, optical_fiber, ahc039 and ahc058")
    # Disk parking is launch-local; do not inherit another machine's directory.
    merged["trainer_offload_dir"] = args.trainer_offload_dir
    from search.sampler import parent_selection_mode
    merged["parent_selection"] = parent_selection_mode(merged)
    merged["uct"] = merged["parent_selection"] == "uct"
    if saved and merged["parent_selection"] != parent_selection_mode(saved):
        raise ValueError("parent_selection must match the saved run on resume")
    if merged["parent_selection"] == "puct_fixed" and merged.get("hadamard_diverse_parents", 0):
        raise ValueError("puct_fixed cannot be combined with hadamard_diverse_parents")
    # Trainer/evaluator modes are launch-scoped.
    task_revision = {
        "erdos": "-erdos-evaluator",
        "ac2": "-ac2-seeds",
        "circle_packing": "-circle-packing",
        "optical_fiber": "-optical-localfem-1530-1570-converged-v2",
        "ahc039": "-ahc039-cpp20-public150-v1",
        "ahc058": "-ahc058-cpp20-public150-v1",
    }.get(merged["problem"], "")
    if merged["problem"] in UPSTREAM_ARCHIVE_PROBLEMS:
        merged["max_buffer_size"] = ydict.get("max_buffer_size", 1000)
        merged["topk_children_per_parent"] = ydict.get("topk_children_per_parent", 2)
        task_revision += (
            f"-archive-puct-{merged['max_buffer_size']}-{merged['topk_children_per_parent']}"
        )
    merged["rollout_prompt_revision"] = UPSTREAM_COMMIT + task_revision
    if (merged["problem"] in {"ahc039", "ahc058"} and saved
            and saved.get("rollout_prompt_revision") != merged["rollout_prompt_revision"]):
        raise ValueError("AHC prompt/evaluator revision changed; start a fresh run")
    if (merged["problem"] == "optical_fiber" and saved
            and saved.get("rollout_prompt_revision") != merged["rollout_prompt_revision"]):
        raise ValueError(
            "Optical convergence requirements changed. Start a fresh run; "
            "old scores cannot be reused without evaluation under the new benchmark.")
    if merged["problem"] == "hadamard":
        from prompts.task.hadamard import PROMPT_REVISION
        merged["rollout_prompt_revision"] = PROMPT_REVISION + task_revision
        if merged.get("hadamard_failure_feedback"):
            merged["rollout_prompt_revision"] += "-feedback4-top5-v1"
        if merged.get("hadamard_diverse_parents", 0):
            merged["rollout_prompt_revision"] += f"-diverse{merged['hadamard_diverse_parents']}-v1"
    if merged["problem"] == "sums_diffs":
        from prompts.task.sums_diffs import PROMPT_REVISION
        if saved and saved.get("rollout_prompt_revision", "").split("-archive-puct-", 1)[0] != PROMPT_REVISION:
            raise ValueError("Sum–difference prompt/evaluator revision changed; start a fresh run")
        merged["rollout_prompt_revision"] = PROMPT_REVISION + task_revision
    if merged["problem"] == "ac1":
        if resume_dir is None or saved.get("ac1_ttt_rollouts"):
            merged["ac1_ttt_rollouts"] = True
            merged.pop("ac1_archive_seed", None)
            merged["rollout_prompt_revision"] = f"{UPSTREAM_COMMIT}-ac1-ttt-rollouts"
        elif saved.get("ac1_archive_seed") is not None:
            # Preserve the draws and score units of existing checkpoints.
            merged["ac1_archive_seed"] = int(saved["ac1_archive_seed"])
            merged["rollout_prompt_revision"] = f"{UPSTREAM_COMMIT}-ac1-archive"
        else:
            merged.pop("ac1_archive_seed", None)
    else:
        merged.pop("ac1_archive_seed", None)
        merged.pop("ac1_ttt_rollouts", None)
    if merged["problem"] == "ac1":
        from prompts.task.ac1 import PROMPT_REVISION
        # Before the selector existed, AC1 always showed the TTT LP example.
        start = saved.get("ac1_start", "ttt") if saved else merged.get("ac1_start", "fft")
        merged["ac1_start"] = start
        merged["rollout_prompt_revision"] += f"-{PROMPT_REVISION}-{start}-seed-v1"
    elif merged["problem"] == "ac2":
        merged["rollout_prompt_revision"] += (
            "-ttt-seed" if merged.get("ac2_start") == "ttt" else "-fft-seed-v1")
        if merged.get("ac2_prompt"):
            merged["rollout_prompt_revision"] += f"-{merged['ac2_prompt']}"
    merged["fused_long_attention"] = bool(args.fused_long_attention)
    merged["no_train"] = bool(args.no_train)
    merged["local_eval_workers"] = (args.local_eval_workers if args.local_eval_workers is not None
                                    else ydict.get("local_eval_workers"))
    if merged["local_eval_workers"] is not None and merged["local_eval_workers"] < 1:
        parser.error("--local-eval-workers must be a positive integer")
    from runtime.evaluation_config import configure_evaluation
    configure_evaluation(merged, ydict, saved, args, resume_dir)
    merged["eval_progress_interval_s"] = ydict.get(
        "eval_progress_interval_s", DEFAULT_EVAL_PROGRESS_INTERVAL_S)
    coder_name = merged.get("coder_model_name")
    if not isinstance(coder_name, str) or not coder_name.strip():
        raise ValueError("coder_model_name must be a non-empty checkpoint name or path")
    coder_name = local_checkpoint(coder_name.strip(), merged["hardware_profile"])
    coder_basename = _model_basename(coder_name)
    if not coder_basename.startswith("gpt-oss-"):
        raise ValueError("coder_model_name must select a GPT-OSS checkpoint")
    if saved:
        saved_basename = _model_basename(saved["coder_model_name"])
        if ({saved_basename, coder_basename} <= PACKED_GPT_OSS_PROFILES
                and saved_basename != coder_basename):
            raise ValueError("--resume requires the same GPT-OSS model size as the saved run")
    merged["coder_model_name"] = coder_name
    # Effective short limits in a saved run are not long-context overrides.
    if saved.get("context_short") and not merged["context_short"]:
        for key in ("max_seq_length", "max_new_tokens"):
            if key not in ydict and getattr(args, key, None) is None:
                merged.pop(key, None)
                profile_explicit_keys.discard(key)
    _apply_coder_model_profile(merged, profile_explicit_keys)
    packed_gpt_oss = merged.get("coder_model_profile") in PACKED_GPT_OSS_PROFILES
    if packed_gpt_oss:
        # Saved attention-only runs keep their original parameter/optimizer layout.
        merged["gpt_oss_shared_lora"] = (
            bool(saved.get("gpt_oss_shared_lora", False)) if resume_dir is not None
            else not merged["no_train"])
    if ("coder_reasoning_effort" in merged
            and str(merged["coder_reasoning_effort"]).lower()
            not in {"low", "medium", "high"}):
        raise ValueError(
            "GPT-OSS coder reasoning supports low, medium, or high; high is "
            "its maximum native effort")
    _resolve_coder_token_limits(merged)

    if args.problem_type is not None:
        merged["problem_type"] = args.problem_type

    # vLLM is an inference engine, not a differentiable trainer. Treat the
    # convenient `--backend vllm` spelling as the complete no-Unsloth mode.
    if str(merged["backend"]).lower() == "vllm":
        merged["backend"] = "hf"
        merged["generation_backend"] = "vllm"
        print("[config] vLLM mode: HF+PEFT training + vLLM generation")

    generation_backend = str(merged["generation_backend"]).lower()
    if generation_backend not in ("hf", "vllm"):
        raise ValueError("generation_backend must be 'hf' or 'vllm'")
    merged["generation_backend"] = generation_backend
    advantage_mode = str(merged.get("advantage_mode") or
                         os.environ.get("TTT_LAUNCH_ADVANTAGE_DEFAULT", "entropic")).lower()
    if advantage_mode not in ADVANTAGE_MODES:
        raise ValueError(f"advantage_mode must be one of {ADVANTAGE_MODES}")
    merged["advantage_mode"] = advantage_mode
    saved_mode = str(saved.get("advantage_mode") or "entropic").lower()
    if saved and advantage_mode != saved_mode:
        raise ValueError(f"Resume this run with its saved advantage mode ({saved_mode}) and reward scale")
    merged.setdefault("hinge2_kappa_above", 0.25)
    merged.setdefault("hinge2_kappa_below", 1.0)
    validate_hinge2_kappas(merged)
    validate_reset_settings(merged)
    # Use zero in config to disable top-k filtering in both backends.
    merged["sampling_top_k"] = 0
    if "min_p" in merged:
        merged["sampling_min_p"] = float(merged["min_p"])
    else:
        merged.setdefault("sampling_min_p", None)
    _resolve_policy_options(merged)
    raw_tp = merged["vllm_tensor_parallel_size"]
    tp = (0 if str(raw_tp or '').strip().lower() in ('', 'auto') else int(raw_tp))
    pp = int(merged["vllm_pipeline_parallel_size"] or 1)
    if tp < 0 or pp < 1:
        raise ValueError("vLLM TP must be >= 0 and PP must be >= 1")
    sleep_level = int(merged.get("vllm_sleep_level", 2))
    if sleep_level not in (1, 2):
        raise ValueError("vllm_sleep_level must be 1 or 2")
    merged["vllm_sleep_level"] = sleep_level
    merged["vllm_staged_loading"] = bool(merged.get("vllm_staged_loading", True))

    # Resolve every physical role from one ordered inventory. run.sh exports
    # AVAILABLE_GPUS and that environment value is authoritative over old YAML
    # and resumed role fields. Direct Python invocations fall back to the legacy
    # inventory key, CUDA visibility, then one training device.
    from runtime.gpu_runtime import (allocate_gpu_roles,
                             derive_vllm_parallel_layout,
                             detect_attention_heads, parse_gpu_ids,
                             query_gpu_memory, resolve_memory_settings,
                             validate_attention_heads, validate_selected_gpus,
                             vllm_runtime_reserve_gib)

    inventory_source = "AVAILABLE_GPUS"
    inventory_value = os.environ.get("AVAILABLE_GPUS")
    if inventory_value is None:
        inventory_source = "legacy fallback"
        inventory_value = (args.available_gpu_ids
                           if args.available_gpu_ids is not None
                           else merged.get("available_gpu_ids"))
        if not str(inventory_value or '').strip():
            inventory_value = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not str(inventory_value or '').strip():
            inventory_value = str(int(merged.get("training_gpu_id", 0)))
        print("[config] warning: AVAILABLE_GPUS is unset; use run.sh so the "
              "ordered physical inventory is authoritative")

    available_gpu_ids = parse_gpu_ids(inventory_value, field=inventory_source)
    roles = allocate_gpu_roles(
        available_gpu_ids, merged["problem"], merged.get("problem_type"))
    os_scheduled_cpu_evaluation = (not roles.gpu_problem
                                   and merged["hardware_profile"] == "H100"
                                   and merged["evaluation_backend"] != "shared")
    if not roles.gpu_problem:
        if merged["problem"] == "ac1":
            if merged.get("eval_cpus") != 1:
                merged["eval_cpus"] = 2
            merged["reward_workers"] = 1
        if not os_scheduled_cpu_evaluation and merged["evaluation"]["local"]:
            if int(merged.get('reward_workers', 0) or 0) < 1:
                raise ValueError(
                    "Isolated evaluation requires reward_workers >= 1; "
                    "reward_workers is the concurrent process count per CPU")
            # Fail before model loading when the host cannot enforce affinity.
            _isolated_evaluation_cpu_ids()
    training_gpu_id = roles.training
    gpu_ids = roles.generation
    # Training and rollout phases alternate residency, so every rollout card
    # can also hold a shard of the trainable model. In gpu_mode the exclusive
    # evaluation card is absent from roles.generation and remains untouched.
    training_gpu_ids = list(gpu_ids)
    evaluation_gpu_id = roles.evaluation

    # Explicit CLI role flags are accepted only as assertions. They may not
    # silently override the launcher inventory.
    assertions = [
        ("--training-gpu-id", args.training_gpu_id, training_gpu_id),
        ("--evaluation-gpu-id", args.evaluation_gpu_id, evaluation_gpu_id),
        ("--num-gpus", args.num_gpus, len(gpu_ids)),
    ]
    for flag, actual, expected in assertions:
        if actual is not None and actual != expected:
            raise ValueError(f'{flag}={actual} conflicts with {inventory_source}; derived value is {expected}')
    if args.gpu_ids is not None:
        asserted = parse_gpu_ids(args.gpu_ids, field="--gpu-ids")
        if asserted != gpu_ids:
            raise ValueError(
                f"--gpu-ids={asserted} conflicts with {inventory_source}; "
                f"derived generation group is {gpu_ids}")
    if args.kernel_gpu_id is not None and args.kernel_gpu_id != evaluation_gpu_id:
        raise ValueError(
            f"--kernel-gpu-id={args.kernel_gpu_id} conflicts with "
            f"{inventory_source}; derived evaluation GPU is {evaluation_gpu_id}")

    merged["training_gpu_id"] = training_gpu_id
    merged["training_gpu_ids"] = ",".join(str(x) for x in training_gpu_ids)
    merged["num_training_gpus"] = len(training_gpu_ids)
    merged["available_gpu_ids"] = ",".join(str(x) for x in roles.available)
    merged["gpu_ids"] = ",".join(str(x) for x in gpu_ids)
    merged["num_gpus"] = len(gpu_ids)
    merged["evaluation_gpu_id"] = evaluation_gpu_id
    merged["sequential_generation"] = roles.sequential_generation
    merged["evaluation_shares_generation"] = roles.evaluation_shares_generation
    merged["reserve_last_gpu_for_evaluation"] = bool(
        roles.gpu_problem and not roles.evaluation_shares_generation
        and evaluation_gpu_id != training_gpu_id)

    if roles.gpu_problem:
        trimul = str(merged.get("problem_type") or "").lower() == "trimul"
        profile = merged["hardware_profile"]
        if trimul and profile in HOPPER_GPU_MEMORY_GIB:
            if args.gpu_type is not None and args.gpu_type.strip().upper() != profile:
                raise ValueError(f"TriMul --gpu-type must match hardware_profile {profile}")
            merged["gpu_type"] = profile
            merged["rollout_prompt_revision"] = f"{UPSTREAM_COMMIT}-trimul-{profile.lower()}"
        if not str(merged.get('gpu_type') or '').strip():
            merged["gpu_type"] = "H100"
            print("[config] gpu_mode gpu_type not set; defaulting explicitly to H100")
        merged["kernel_gpu_id"] = evaluation_gpu_id
        merged["reward_workers"] = len(gpu_ids) if trimul else 1
        print(f'[config] gpu_mode uses {merged["reward_workers"]} evaluation '
              'worker(s), one benchmark at a time per GPU')

    memory = query_gpu_memory()
    validate_selected_gpus(roles, memory, hardware_profile=merged["hardware_profile"])

    requested_backend = str(merged["backend"]).strip().lower()
    merged["backend"] = _resolve_training_backend(requested_backend, coder_name)
    if requested_backend not in ("auto", merged["backend"]):
        print("[backend] GPT-OSS Unsloth BNB checkpoints require the patched "
              f"expert loader; switching {requested_backend} -> "
              f"{merged['backend']}")
    if packed_gpt_oss:
        if bool(merged.get("load_in_4bit", False)):
            raise ValueError(
                f"{coder_basename.upper()} uses packed MXFP4 for LoRA training. Set load_in_4bit: false.")
        if merged["backend"] != "unsloth":
            raise ValueError(f"{coder_basename.upper()} aligned training requires backend: unsloth")
    training_memory_fraction = float(merged.get("training_memory_fraction", 0.80))
    if not 0.0 < training_memory_fraction <= 0.90:
        raise ValueError("training_memory_fraction must be in (0, 0.90]")
    merged["training_memory_fraction"] = training_memory_fraction
    training_budgets = _resolve_training_memory_budgets(
        training_gpu_ids, memory, max_fraction=training_memory_fraction)
    _validate_known_training_capacity(
        coder_name, training_budgets, replicated=not merged["no_train"])
    merged["training_max_memory_gib"] = training_budgets
    if training_budgets:
        print(f'[memory] training weight budgets by logical GPU: {training_budgets} GiB')

    if not merged["no_train"]:
        process_backend_supported = (
            merged["backend"] == "hf"
            or (merged["backend"] == "unsloth" and packed_gpt_oss))
        if (len(training_gpu_ids) < 1 or not process_backend_supported
                or generation_backend != "vllm"):
            raise ValueError(
                "Training requires vLLM generation and at least one training GPU "
                "with an HF LoRA or packed-MXFP4 GPT-OSS Unsloth replica on each GPU.")


    # Consume every rollout GPU. Prefer compatible TP replicas for throughput.
    # If a complete model plus one full-context request would not fit per
    # replica, turn the replica factor into PP so the weights and KV cache are
    # sharded across the exact same GPU inventory.
    if generation_backend == "vllm":
        automatic_runtime_reserve = vllm_runtime_reserve_gib(
            token_scoring=not bool(merged["no_train"]),
        )
        profile_runtime_reserve = merged.get("vllm_runtime_reserve_override_gib")
        merged["vllm_runtime_reserve_gib"] = (
            automatic_runtime_reserve
            if profile_runtime_reserve is None else
            float(profile_runtime_reserve)
        )
        known_heads = detect_attention_heads(coder_name)
        layout = derive_vllm_parallel_layout(
            merged, roles, memory, known_heads, model_name=coder_name)
        merged["vllm_tensor_parallel_size"] = layout.tensor_parallel_size
        merged["vllm_pipeline_parallel_size"] = layout.pipeline_parallel_size
        validate_attention_heads(known_heads, merged["vllm_tensor_parallel_size"], coder_name)
        if layout.pipeline_parallel_size > 1:
            print(f"[config] compatible TP={layout.tensor_parallel_size} "
                  f"replicas need about "
                  f"{layout.unsharded_stage_required_gib:.1f} GiB/GPU, above "
                  f"the {layout.budget_gib:.1f} GiB vLLM budget; using one "
                  f"sharded engine with TP={layout.tensor_parallel_size}, "
                  f"PP={layout.pipeline_parallel_size}")
        elif layout.replicas > 1:
            print(f"[config] {len(gpu_ids)} rollout GPUs form {layout.replicas} "
                  f"parallel vLLM replicas at compatible "
                  f"TP={merged['vllm_tensor_parallel_size']}")
        elif layout.tensor_parallel_size > 1:
            print(f"[config] using one vLLM engine with "
                  f"TP={layout.tensor_parallel_size}; selected layout needs "
                  f"about {layout.unsharded_stage_required_gib:.1f} GiB/GPU "
                  f"within the {layout.budget_gib:.1f} GiB budget")

    for note in resolve_memory_settings(merged, roles, memory, model_name=coder_name):
        print(f"[memory] auto: {note}")

    if (merged.get("problem") in {"ac1", "ac2"}
            and merged.get("coder_model_profile") == "gpt-oss-120b"
            and merged.get("generation_backend") == "vllm"
            and merged.get("hardware_profile") == "RTX6000"):
        # Legacy runners project exact prompt logprobs in one large chunk.
        merged["vllm_max_num_batched_tokens"] = min(int(merged["vllm_max_num_batched_tokens"]), 2048)
        print('[memory] AC GPT-OSS exact scoring: vLLM max batched tokens=2048')

    print(f"[config] AVAILABLE_GPUS={roles.available} ({inventory_source})")
    print(f"[config] GPU roles: train={training_gpu_ids}, "
          f"generation={gpu_ids}, evaluation={gpu_ids if roles.evaluation_shares_generation and roles.gpu_problem else evaluation_gpu_id}; "
          f"sharing={'sequential' if roles.sequential_generation else 'isolated'}")

    # 4) Provide attribute access after the YAML's shared and problem-specific
    # keys have passed their ownership contract.
    # Resumes must keep the reward units stored in the archive and training state.
    from problems.base import TRIMUL_REWARD_POINTS
    reward_task = str(merged.get("problem_type", merged["problem"])).lower()
    if args.trimul_gpu_guard is not None:
        if reward_task != "trimul":
            parser.error("--trimul-gpu-guard requires a TriMul run")
        merged["trimul_gpu_guard"] = True if args.trimul_gpu_guard == "exclusive" else "monitor"
    elif reward_task == "trimul" and "trimul_gpu_guard" in ydict:
        # Evaluation protection follows the launch YAML on resume, not the
        # historical training/search configuration.
        merged["trimul_gpu_guard"] = ydict["trimul_gpu_guard"]
    if reward_task == "trimul":
        from runtime.gpu_cleanup import GUARD_CONFIG_KEYS
        for key in GUARD_CONFIG_KEYS[1:]:
            if key in ydict:
                merged[key] = ydict[key]
    if reward_task == 'trimul' and (not saved) and True:
        merged["fail_score"] = 0.0
        if reward_task in {"trimul", "mla_decode_nvidia"}:
            merged["score_scale"] = 1500.0 if reward_task == "trimul" else 5000.0
        if reward_task == "trimul":
            merged["trimul_reward_points"] = None
            merged["erdos_reward_anchors"] = None
    elif reward_task == "trimul":
        merged["trimul_reward_points"] = (saved.get("trimul_reward_points") if saved
                                          else TRIMUL_REWARD_POINTS)
    if reward_task == "ac1":
        merged["erdos_reward_anchors"] = None
        merged["ac1_reward_version"] = 1
    merged["target_modules"] = tuple(merged["target_modules"])
    cfg = SimpleNamespace(**merged)
    cfg.os_scheduled_cpu_evaluation = os_scheduled_cpu_evaluation
    if (cfg.evaluation_backend not in {"local", "shared"} and cfg.problem not in ROUTED_PROBLEMS):
        raise ValueError(f"Remote evaluation supports {sorted(ROUTED_PROBLEMS)}")
    if (cfg.local_eval_workers is None and cfg.evaluation["local"] and not os_scheduled_cpu_evaluation
            and cfg.problem in {"ac1", "ac2", "erdos", "circle_packing", "denoising", "hadamard", "sums_diffs"}):
        _isolated_ac1_cpu_pairs(cfg)
    if cfg.generation_backend == 'vllm' and int(cfg.num_gpus or 0) < 1:
        raise ValueError("vLLM generation requires num_gpus >= 1")
    if cfg.generation_backend == "vllm":
        resolved_tp = int(cfg.vllm_tensor_parallel_size or 0)
        pp = int(cfg.vllm_pipeline_parallel_size)
        if resolved_tp == 0:
            if int(cfg.num_gpus or 0) % pp:
                raise ValueError("vLLM generation GPU count must be divisible by PP")
            resolved_tp = int(cfg.num_gpus or 0) // pp
        engine_gpus = resolved_tp * pp
        if engine_gpus < 1 or int(cfg.num_gpus or 0) % engine_gpus:
            raise ValueError(
                f"num_gpus={cfg.num_gpus} cannot form complete vLLM groups of "
                f"TP={resolved_tp} * PP={pp}")
        replicas = int(cfg.num_gpus or 0) // engine_gpus
        print(f"[config] vLLM engines: {replicas} "
              f"replica(s), TP={resolved_tp}, PP={pp}, "
              f"{engine_gpus} GPU(s)/engine")
    merged["_resume_dir"] = str(resume_dir) if resume_dir is not None else None
    merged["_finish_pending_step"] = args.finish_pending_step
    merged["_resume_pending_evaluations"] = args.resume_pending_evaluations
    return cfg, merged


def _isolated_evaluation_cpu_ids(cfg=None):
    """Use the allowed cpuset, excluding reserved inference cores."""
    if not (hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity")):
        raise RuntimeError("Isolated CPU evaluation requires Linux CPU affinity support")
    dedicated = os.environ.get("TTT_DEDICATED_EVAL_CPU_IDS")
    if dedicated is not None:
        # The suite already reserved separate model cores. Do not remove another
        # inference reservation from this private pool or fall back to model CPUs.
        # Preserve the launcher's order: one SMT thread from each core comes first.
        cpu_ids = [int(cpu) for cpu in dedicated.split(",") if cpu.strip()]
        if not cpu_ids or min(cpu_ids) < 0 or len(cpu_ids) != len(set(cpu_ids)):
            raise ValueError("TTT_DEDICATED_EVAL_CPU_IDS must contain distinct nonnegative CPUs")
        return cpu_ids
    launch_cpus = os.environ.get("TTT_LOCAL_EVAL_CPU_IDS")
    cpu_ids = (sorted({int(cpu) for cpu in launch_cpus.split(",")})
               if launch_cpus else sorted(int(cpu) for cpu in os.sched_getaffinity(0)))
    if not cpu_ids:
        raise RuntimeError("Isolated CPU evaluation found no CPUs in the allowed cpuset")
    if cfg is not None and getattr(cfg, "generation_backend", None) == "vllm":
        reserved = set(generation_cpu_ids(
            getattr(cfg, "hardware_profile", "RTX6000"), len(_parse_gpu_ids(cfg.gpu_ids)),
            cpu_ids=cpu_ids))
        cpu_ids = [cpu for cpu in cpu_ids if cpu not in reserved]
    return cpu_ids


def _isolated_ac1_cpu_pairs(cfg, *, max_workers=None):
    """Assign CPU groups to workers, sharing groups when workers outnumber them."""
    cpu_ids = _isolated_evaluation_cpu_ids(cfg)
    cpus_per_eval = max(1, int(getattr(cfg, "eval_cpus", 2)))
    pairs = [tuple(cpu_ids[index:index + cpus_per_eval])
             for index in range(0, len(cpu_ids) - cpus_per_eval + 1, cpus_per_eval)]
    worker_limit = getattr(cfg, "local_eval_workers", None)
    if not pairs and cpu_ids and worker_limit is not None:
        pairs = [tuple(cpu_ids)]
    if not pairs and getattr(cfg, "evaluation_backend", "local") != "mixed":
        raise RuntimeError(f"isolated evaluation requires {cpus_per_eval} available logical CPUs")
    if pairs and worker_limit is not None:
        if max_workers is not None:
            worker_limit = min(worker_limit, max_workers)
        pairs = [pairs[index % len(pairs)] for index in range(worker_limit)]
    return pairs
