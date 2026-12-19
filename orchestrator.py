"""TTT-Discover multi-problem runner with test-time LoRA training.

Configuration: saved settings, current YAML rollout controls, then CLI.
Entropic training uses adaptive-beta, leave-one-out group advantages.
Hinge adjusts those group advantages against the best prior valid reward.
Both modes use the TTT token-summed importance-sampling update.
"""

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)


import os
import sys
import json
import math
import random
import re
import shutil
import threading
import time
from contextlib import ExitStack, nullcontext
from dataclasses import asdict
from functools import partial
from runtime import trimul_evaluation, trimul_reporting
from runtime.host_memory import HostMemoryUnavailable, HostMemoryTimeout
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from config_validation import (
    DEFAULT_EVAL_PROGRESS_INTERVAL_S,
    HINGE_MODES,
    PARENT_SELECTION_MODES,
    UPSTREAM_ARCHIVE_PROBLEMS,
)
from generation.output_validation import (
    coder_output_issue, ttt_ac1_program, ttt_ac1_python_block, ttt_ac1_response_code,
)
# Same-name aliases retain entrypoint exports used by existing tools/tests.
from diagnostics.console import (
    _NoticeRoutingStream as _NoticeRoutingStream,
    _TerminalLogSink as _TerminalLogSink, _TerminalTeeStream as _TerminalTeeStream,
    _TimestampedLineStream as _TimestampedLineStream, _install_console_timestamps, _install_terminal_log,
    _route_dependency_notices, bind_setting_log, setting_log_only,
)
from diagnostics.evaluation_progress import CpuEvaluationProgress, write_progress_line
from models.coder_profiles import (
    PACKED_GPT_OSS_PROFILES, _coder_model_profile as _coder_model_profile,
    _coder_vllm_persistent_workers, _model_basename as _model_basename,
)
from runtime.configuration import (
    _build_arg_parser as _build_arg_parser,
    _isolated_ac1_cpu_pairs,
    _isolated_evaluation_cpu_ids,
    _normalize_saved_advantage_config as _normalize_saved_advantage_config,
    _parse_gpu_ids,
    _resolve_training_backend as _resolve_training_backend,
    _resolve_training_memory_budgets as _resolve_training_memory_budgets,
    _validate_known_training_capacity as _validate_known_training_capacity,
    load_config,
)
from runtime.hardware_profiles import HOPPER_GPU_MEMORY_GIB, uses_throughput_profile
from training.fast_distributed import _move_optimizer_state, _restore_optimizer_state_to_parameters
from training.trainers import (
    ProcessDistributedTrainer,
    _initialize_behavior_logprobs as _initialize_behavior_logprobs,
    _prepare_entropic_overlap_group,
    compute_group_advantages,
    compute_token_logprobs as compute_token_logprobs,
    reference_logprob_mean,
)
from training.hinge import hinge_advantages
from training.rollout_policy import ReferenceResetState
from runtime.run_supervisor import restart_training


_ANSI_ORANGE = "\033[38;5;208m"
_ANSI_YELLOW = "\033[93m"
_ANSI_RESET = "\033[0m"


def _pin_training_process(training_gpu_ids) -> None:
    """Expose the ordered training/model-parallel group before CUDA imports."""
    ids = _parse_gpu_ids(training_gpu_ids)
    if not ids:
        raise ValueError("training_gpu_ids must contain at least one GPU")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    visible = ",".join(str(gpu_id) for gpu_id in ids)
    os.environ["CUDA_VISIBLE_DEVICES"] = visible
    os.environ["TTT_TRAINING_GPU_ID"] = str(ids[0])
    os.environ["TTT_TRAINING_GPU_IDS"] = visible
    logical = ",".join(f"cuda:{idx}" for idx in range(len(ids)))
    print(f'[gpu] trainer model-parallel group: physical {ids} (logical {logical})')


def _attention_head_count(model) -> int:
    cfg = getattr(model, "config", None)
    for _ in range(3):
        if cfg is None:
            return 0
        for name in ("num_attention_heads", "n_head", "num_heads"):
            value = getattr(cfg, name, None)
            if value:
                return int(value)
        cfg = getattr(cfg, "text_config", None)
    return 0


# ======================================================================
# Generation
# ======================================================================
def _generate_batch(model, tokenizer, inputs, input_len, n_samples, cfg):
    """
    Generate n_samples completions for a SINGLE prompt in ONE batched
    model.generate() call (via num_return_sequences). Returns a list of
    (text, gen_token_ids).
    """
    import torch
    from generation.gen_workers import _canonical_generated_text

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id or eos_id

    max_new_tokens = min(int(cfg.max_new_tokens), int(cfg.max_seq_length) - int(input_len))
    if max_new_tokens < 1:
        return [("", []) for _ in range(int(n_samples))]

    policy_sampling = {}
    sampling_top_k = getattr(cfg, "sampling_top_k", None)
    sampling_min_p = getattr(cfg, "sampling_min_p", None)
    if sampling_top_k is not None:
        policy_sampling["top_k"] = int(sampling_top_k)
    if sampling_min_p is not None:
        policy_sampling["min_p"] = float(sampling_min_p)
    policy_sampling.update(top_k=0, repetition_penalty=1.0)

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            **policy_sampling,
            pad_token_id=pad_id,
            num_return_sequences=n_samples,
        )
    results = []
    for i in range(out.shape[0]):
        gen_ids = out[i, input_len:].tolist()
        if eos_id is not None and eos_id in gen_ids:
            gen_ids = gen_ids[: gen_ids.index(eos_id) + 1]
        decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
        text = _canonical_generated_text(tokenizer, gen_ids, decoded)
        results.append((text, gen_ids))
    return results


def generate_responses(model, tokenizer, prompt_text: str, group_size: int, cfg):
    """
    Generate `group_size` responses from a single prompt, batched.

    Try to generate all `group_size` at once. If OOMs, halve the
    per-call batch size and retry, accumulating until we have group_size
    responses. This keeps the algorithm identical (still group_size IID
    samples from the same policy) while using the GPU in parallel.

    Returns (list of (text, gen_token_ids), prompt_len_in_tokens).
    Short-context results also include logprobs and the injected-token span.
    """
    import torch
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    input_len = inputs.input_ids.shape[1]
    if getattr(cfg, "context_short", False):
        from generation.gen_workers import _hf_short_result
        options = dict(temperature=cfg.temperature, top_p=cfg.top_p,
                       top_k=getattr(cfg, "sampling_top_k", 0),
                       min_p=getattr(cfg, "sampling_min_p", 0),
                       phase1_context=getattr(cfg, "phase1_context", None))
        return ([_hf_short_result(model, tokenizer, inputs.input_ids[0].tolist(),
                                  model.device, options) for _ in range(group_size)], input_len)

    responses = []
    remaining = group_size
    # Start by trying the whole group in one call. Cap the first attempt at the
    # micro-batch size when set, so the single-GPU path honors the same per-call
    # ceiling as the multi-GPU workers; OOM halving still applies below it.
    mb = int(getattr(cfg, "gen_micro_batch", 0) or 0)
    batch = group_size if (mb <= 0 or mb > group_size) else mb

    while remaining > 0:
        n = min(batch, remaining)
        try:
            chunk = _generate_batch(model, tokenizer, inputs, input_len, n, cfg)
            responses.extend(chunk)
            remaining -= n
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch == 1:
                # Can't even do one — re-raise, nothing we can do
                raise
            batch = max(1, batch // 2)
            print(f"  [oom] halving generation batch size to {batch}")

    return responses, input_len


def generate_prompt_jobs(model, tokenizer, prompts_by_group, counts_by_group,
                         cfg, *, max_new_tokens=None, temperature=None,
                         top_p=None, top_k=None, min_p=None, cap_state=None,
                         context_short=None):
    """Stream locally generated rollouts from cross-prompt HF batches."""
    if len(prompts_by_group) != len(counts_by_group):
        raise ValueError("counts_by_group must align with prompts_by_group")
    # This local path owns its sampling arguments, including top_k=0.
    # Use the existing per-prompt OOM-aware micro-batcher instead of an
    # external HF helper that may inherit a top-k generation default.
    policy_cfg = SimpleNamespace(**vars(cfg))
    policy_cfg.temperature = 1.0
    policy_cfg.top_p = 1.0
    policy_cfg.sampling_top_k = 0
    policy_cfg.sampling_min_p = 0.0
    if max_new_tokens is not None:
        policy_cfg.max_new_tokens = int(max_new_tokens)
    if context_short is not None:
        policy_cfg.context_short = context_short
    for group_idx, (prompt, count) in enumerate(zip(prompts_by_group, counts_by_group)):
        if int(count) > 0:
            responses, _ = generate_responses(model, tokenizer, prompt, int(count), policy_cfg)
            yield group_idx, responses
    return


# ======================================================================
# LoRA adapter sync (main process -> generation workers)
# ======================================================================
def _as_float_list(seq, max_len: int = 4096):
    """
    Coerce a construction to a plain list of floats for the rollout meta.

    Returns None when absent, and refuses anything longer than max_len so a
    problem with a huge construction cannot bloat every meta file. 0 disables
    saving entirely.
    """
    if seq is None or max_len == 0:
        return None
    try:
        out = [float(x) for x in seq]
    except (TypeError, ValueError):
        return None
    if not out or (max_len > 0 and len(out) > max_len):
        return None
    return out


def _saved_evaluator_output(stdout):
    # Preserve the prompt's last 500 characters even on artifact-only resume.
    text = (stdout or "").strip()
    if len(text) > 2000:
        return text[:995] + "\n...\n" + text[-1000:]
    return text


def _evaluated_rollout_meta(pending_meta, result, *, construction_limits=None):
    """Add one completed CPU evaluation to its provisional rollout metadata."""
    if result.metrics.get("ahc_driver_failed"):
        return {**pending_meta, "status": "evaluation_failed", "failure_kind": "infrastructure",
                "exception_type": "AHCDriverError", "msg": result.msg}
    return {
        **pending_meta,
        "status": "evaluated",
        "reward": float(result.reward),
        "raw_score": (
            float(result.raw_score) if result.raw_score is not None else None),
        "valid": bool(result.valid),
        "parsed": bool(result.parsed),
        "ran": bool(result.ran),
        "msg": result.msg,
        "failure_kind": result.failure_kind,
        "sandbox_stdout": _saved_evaluator_output(result.stdout),
        "poisson": result.poisson,
        **result.metrics,
        **(_archive_construction_metadata(result, construction_limits)
           if construction_limits is not None else {}),
        **({"geometry": json.dumps(result.geometry, allow_nan=False)}
           if result.geometry is not None else {}),
    }


def _archive_construction_metadata(result, limits):
    construction = result.construction
    length = len(construction) if construction is not None else 0
    meta = {"construction_length": length}
    low, high = limits
    if result.valid and low <= length <= high:
        # Retain every admissible construction for exact replay, even beyond
        # the ordinary construction limit used for plotting/debug metadata.
        coefficients = []
        for value in construction:
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, np.longdouble):
                value = {"longdouble": str(value)}
            coefficients.append(value)
        meta["construction"] = json.dumps(coefficients)
    return meta


def _rollout_advantage_fields(advantage, *, ttt_advantage, ttt_sibling_max, ttt_adaptive_beta, parent_raw_score):
    """Write the unweighted components and the applied advantage together."""
    return {
        "ttt_advantage": float(ttt_advantage),
        "advantage": float(advantage),
        "ttt_sibling_max": float(ttt_sibling_max),
        "ttt_adaptive_beta": float(ttt_adaptive_beta) if ttt_adaptive_beta is not None else None,
        "parent_raw_score": float(parent_raw_score) if parent_raw_score is not None else None,
    }


def _advance_live_best_raw(result, current, problem):
    if not bool(getattr(result, "valid", False)):
        return current, None
    try:
        value = float(result.raw_score)
    except (TypeError, ValueError):
        return current, None
    if not math.isfinite(value):
        return current, None
    if current is not None and not (
            value > current if problem.maximize else value < current):
        return current, None
    if problem.name in {"ahc039", "ahc058"}:
        from evaluation.ahc_reporting import format_score
        return value, f"best {problem.metric_name}: {format_score(value)}"
    return value, f"best {problem.metric_name}: {value:.9f}"


def _adapter_dir(exp_dir, step_idx):
    from pathlib import Path
    return str(Path(exp_dir) / f"adapter_step{step_idx:03d}")


def _adapter_exists(exp_dir):
    from pathlib import Path
    p = Path(exp_dir)
    return any(p.glob("adapter_step*"))


def _save_adapter(model, exp_dir, step_idx, *, directory_name=None, base_policy=False):
    """
    Save the current LoRA adapter to disk so generation workers can load it.
    The caller writes a new step directory before advancing the checkpoint,
    then prunes superseded snapshots. This preserves crash-safe resume and a
    fresh path for LoRA caches without retaining the full adapter history.
    """
    out_dir = (str(Path(exp_dir) / str(directory_name))
               if directory_name is not None
               else _adapter_dir(exp_dir, step_idx))
    if getattr(model, "_ttt_gpt_oss_shared_lora", False):
        from models.gpt_oss_lora import save_shared_adapter
        save_shared_adapter(model, out_dir, base_policy=base_policy)
    else:
        model.save_pretrained(out_dir)
    return out_dir


def _prune_adapter_snapshots(exp_dir, keep_paths):
    """Delete completed adapter snapshots not required by the live state.

    Retain the learner and any separate frozen KL reference adapter.
    """
    root = Path(exp_dir)
    keep_names = {Path(path).name for path in keep_paths if path is not None}
    removed = []
    for path in root.iterdir():
        is_step_adapter = bool(re.fullmatch(r"adapter_step\d+", path.name))
        if (not is_step_adapter and path.name != "adapter_initial"):
            continue
        if path.name in keep_names:
            continue
        try:
            if path.is_symlink() or path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
            else:
                continue
        except OSError as error:
            print(f'[warn] could not remove superseded adapter {path}: {error}', flush=True)
            continue
        removed.append(path.name)
    return removed


def _live_adapter_snapshots(exp_dir, current_adapter, reference_reset=None):
    """Return the minimal adapter set required to continue this run."""
    keep = [Path(current_adapter)] if current_adapter is not None else []
    if reference_reset is not None and reference_reset.adapter_dir is not None:
        keep.append(Path(exp_dir) / reference_reset.adapter_dir)
    return list(dict.fromkeys(keep))


def _load_adapter(model, adapter_dir, *, announce=True):
    """Load saved LoRA weights into the already-created trainable adapter."""
    if getattr(model, "_ttt_gpt_oss_shared_lora", False):
        from models.gpt_oss_lora import load_shared_adapter
        load_shared_adapter(model, adapter_dir)
        if announce:
            setting_log_only(f"[resume] loaded shared GPT-OSS LoRA adapter from {adapter_dir}")
        return

    import torch
    from peft import set_peft_model_state_dict

    adapter_dir = Path(adapter_dir)
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"checkpoint adapter not found: {adapter_dir}")

    try:
        from peft.utils.save_and_load import load_peft_weights
        weights = load_peft_weights(str(adapter_dir), device=str(next(model.parameters()).device))
    except (ImportError, TypeError):
        safe_path = adapter_dir / "adapter_model.safetensors"
        bin_path = adapter_dir / "adapter_model.bin"
        if safe_path.is_file():
            from safetensors.torch import load_file
            weights = load_file(str(safe_path), device=str(next(model.parameters()).device))
        elif bin_path.is_file():
            try:
                weights = torch.load(str(bin_path), map_location="cpu", weights_only=True)
            except TypeError:
                weights = torch.load(str(bin_path), map_location="cpu")
        else:
            raise FileNotFoundError(f"no adapter weights found under {adapter_dir}")

    set_peft_model_state_dict(model, weights)
    if announce:
        setting_log_only(f"[resume] loaded LoRA adapter from {adapter_dir}")


def _save_training_checkpoint(exp_dir, next_step, adapter_path, sampler, optimizer, *,
                              hinge_frontier=None, reference_reset=None):
    """Atomically save the state required for an exact next-step resume."""
    import torch

    target = Path(exp_dir) / "training_state.pt"
    tmp = target.with_suffix(target.suffix + ".tmp")
    payload = {
        "version": 2,
        "next_step": int(next_step),
        "adapter_dir": Path(adapter_path).name,
        "sampler": sampler.state_dict(),
        "optimizer": optimizer.state_dict(),
        "hinge_frontier": hinge_frontier,
    }
    if reference_reset is not None:
        payload.update(version=4, reference_reset=asdict(reference_reset))
    torch.save(payload, tmp)
    tmp.replace(target)
    return target


def _load_training_checkpoint(exp_dir, *, mmap=False):
    import torch

    path = Path(exp_dir) / "training_state.pt"
    if not path.is_file():
        return None
    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=False, **({"mmap": True} if mmap else {}))
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict) or payload.get("version") not in (1, 2, 3, 4):
        raise ValueError(f"unsupported training checkpoint: {path}")
    if payload["version"] == 3:
        raise ValueError(
            f"{path} used frozen rollout generation. Start a new run for KL reference resets "
            "or resume this experiment with the original code.")
    # Version 1's next-batch fields are no longer required or consumed.
    # Fixed batch sizes come from the resolved saved config / CLI overrides.
    required = ("next_step", "adapter_dir", "sampler", "optimizer")
    for key in required:
        if key not in payload:
            raise ValueError(f"training checkpoint is missing {key!r}: {path}")
    if payload["version"] == 4:
        state = payload.get("reference_reset")
        if not isinstance(state, dict) or not {"adapter_dir", "scores"} <= state.keys():
            raise ValueError(f"Missing KL reference reset state in checkpoint: {path}")
        reset = ReferenceResetState(**state)
        if reset.adapter_dir is not None and not (Path(exp_dir) / reset.adapter_dir).is_dir():
            raise FileNotFoundError(f"KL reference adapter not found: {Path(exp_dir) / reset.adapter_dir}")
    saved_sampler = payload["sampler"]
    if not isinstance(saved_sampler, dict):
        raise ValueError(f"invalid sampler checkpoint: {path}")
    saved_mode = saved_sampler.get("selection_mode")
    if saved_mode is not None and saved_mode not in PARENT_SELECTION_MODES:
        raise ValueError(f"unsupported parent_selection {saved_mode!r} in checkpoint {path}")
    frontier = payload.get("hinge_frontier")
    if frontier is not None and (not isinstance(frontier, (int, float)) or not math.isfinite(frontier)):
        raise ValueError(f"invalid hinge frontier in checkpoint {path}")
    return payload


def _legacy_resume_info(exp_dir):
    """Locate the safe restart point for a pre-checkpoint run directory."""
    matches = []
    for path in Path(exp_dir).glob("adapter_step*"):
        try:
            matches.append((int(path.name.removeprefix("adapter_step")), path))
        except ValueError:
            continue
    if not matches:
        initial_adapter = Path(exp_dir) / "adapter_initial"
        if initial_adapter.is_dir():
            return 0, initial_adapter
        raise FileNotFoundError(
            "this older run has no training_state.pt and no adapter_step* "
            "directory; the trained policy cannot be resumed"
        )
    # Legacy adapters were written immediately before their numbered step.
    return max(matches, key=lambda item: item[0])


def _restore_legacy_archive(sampler, exp_dir, before_step, *, tokenizer=None):
    """Recover valid candidates from rollout files that predate checkpoints."""
    from evaluation.reward import extract_python_code
    from experiment_io import load_rollout_token_ids
    from search.sampler import State

    states = []
    total_rollouts = 0
    pattern = "step*/step*_group*_rollout*.meta.json"
    for meta_path in sorted(Path(exp_dir).glob(pattern)):
        try:
            meta = json.loads(meta_path.read_text())
            step = int(meta.get("step", -1))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        if step < 0 or step >= before_step:
            continue
        total_rollouts += 1
        if not meta.get("valid"):
            continue
        text_path = meta_path.with_name(meta_path.name.removesuffix(".meta.json") + ".txt")
        try:
            if sampler.problem_name in {"ahc039", "ahc058"}:
                from generation.output_validation import ttt_cpp_program, ttt_response_text
                token_path = text_path.with_suffix(".tokens.zlib")
                response = (ttt_response_text(tokenizer, load_rollout_token_ids(token_path))
                            if tokenizer is not None and token_path.is_file()
                            else text_path.read_text(errors="replace"))
                code = ttt_cpp_program(response)
            elif sampler.ac1_ttt_rollouts or sampler.problem_name == "denoising":
                token_path = text_path.with_suffix(".tokens.zlib")
                if tokenizer is not None and token_path.is_file():
                    code = ttt_ac1_response_code(tokenizer, load_rollout_token_ids(token_path))
                else:
                    code = ttt_ac1_python_block(text_path.read_text(errors="replace"))
            else:
                code = extract_python_code(text_path.read_text(errors="replace"))
        except OSError:
            code = None
        if not code:
            continue
        try:
            reward = float(meta.get("reward", 0.0))
            raw = meta.get("raw_score")
            raw = float(raw) if raw is not None else None
            construction = (_saved_archive_construction(meta, sampler.construction_limits)
                            if sampler.construction_limits is not None
                            else meta.get("construction"))
        except (TypeError, ValueError):
            continue
        states.append(State.make(
            timestep=step, value=reward, code=code, raw_score=raw,
            construction=construction,
            observation=str(meta.get("sandbox_stdout") or ""),
            previous_raw_score=meta.get("parent_raw_score"),
            poisson=meta.get("poisson"),
            construction_length=meta.get("construction_length"),
            metrics=({key: meta[key] for key in (
                "determinant_ratio", "abs_determinant", "validity", "eval_time", "combined_score")
                if key in meta} if sampler.problem_name == "hadamard" else None),
        ))
    sampler.import_legacy_states(states, total_expansions=total_rollouts)
    return len(states), total_rollouts


def _restore_archive_observations(sampler, exp_dir):
    """Backfill evaluator output for checkpoints created before State carried it."""
    targets = {}
    for state in sampler._states:
        if not getattr(state, "observation", ""):
            targets.setdefault(str(state.id), []).append(state)
    for state in (sampler._best_raw_min, sampler._best_raw_max):
        if state is not None and not getattr(state, "observation", ""):
            targets.setdefault(str(state.id), []).append(state)
    if not targets:
        return 0

    restored = set()
    for meta_path in sorted(Path(exp_dir).glob(
            "step*/step*_group*_rollout*.meta.json")):
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        node_id = str(meta.get("node_id") or "")
        observation = meta.get("sandbox_stdout")
        if node_id not in targets or not isinstance(observation, str) or not observation:
            continue
        for state in targets.pop(node_id):
            state.observation = observation
        restored.add(node_id)
        if not targets:
            break
    return len(restored)


def _literal_float_list(value):
    if value is None:
        return None
    if isinstance(value, list):
        values = value
    elif isinstance(value, str):
        import ast
        try:
            values = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return None
    else:
        return None
    try:
        result = [float(item) for item in values]
    except (TypeError, ValueError):
        return None
    return result if all(math.isfinite(item) for item in result) else None


def _saved_archive_construction(meta, limits):
    """Decode the saved coefficients without rounding integer values."""
    construction = meta.get("construction")
    length = meta.get("construction_length", 0)
    if isinstance(construction, str):
        try:
            construction = json.loads(construction)
        except json.JSONDecodeError:
            if not length:
                return _literal_float_list(construction)
            raise
    low, high = limits
    if low <= length <= high and (construction is None or len(construction) != length):
        raise ValueError("saved rollout is missing its archive construction")
    if construction is not None:
        construction = [
            np.longdouble(value["longdouble"]) if isinstance(value, dict) else value
            for value in construction
        ]
    return construction


def _metadata_is_code_failure(meta):
    """Mirror problems.base.is_code_failure from persisted reward fields."""
    kind = str(meta.get("failure_kind", "") or "").strip().lower()
    if kind:
        return kind == "code"
    if not bool(meta.get("parsed", False)):
        return True
    if bool(meta.get("ran", False)):
        return False
    return "timeout" not in str(meta.get("msg", "") or "").lower()


def _rebind_saved_step_zero_parents(sampler, by_group, count):
    """Bind fresh seed UUIDs to the evaluated step-zero groups when possible."""
    seeds = [state for state in sampler._states
             if state.id in sampler._seed_ids]
    remaining = list(seeds)
    matches = []
    for group in range(int(count)):
        records = by_group.get(group, ())
        if not records:
            return None
        meta = records[0]["meta"]
        construction = meta.get("parent_construction")
        if isinstance(construction, str):
            try:
                construction = json.loads(construction)
            except json.JSONDecodeError:
                return None
        if construction is None:
            return None
        candidates = [
            state for state in remaining
            if int(state.timestep) == int(meta.get("parent_timestep", -1))
            and state.construction is not None
            and np.array_equal(
                np.asarray(state.construction), np.asarray(construction))
        ]
        if len(candidates) != 1:
            return None
        state = candidates[0]
        matches.append((state, str(meta["parent_id"])))
        remaining = [candidate for candidate in remaining if candidate is not state]
    saved_ids = [saved_id for _state, saved_id in matches]
    if len(set(saved_ids)) != len(saved_ids):
        return None
    for state, saved_id in matches:
        if state.id != saved_id:
            sampler.reassign_seed_id(state, saved_id)
    return [state for state, _saved_id in matches]


def _rebind_interrupted_step_zero_selection(sampler, exp_dir, parents):
    """Restore seed UUIDs saved after parent selection and before coder rollout."""
    path = Path(exp_dir) / "step00" / "step00.parents.json"
    if not path.exists():
        return
    rows = sorted(json.loads(path.read_text())["parents"],
                  key=lambda row: int(row["group"]))
    if len(rows) != len(parents):
        return
    if [str(row["parent_id"]) for row in rows] == [str(parent.id) for parent in parents]:
        return

    def same_number(saved, current):
        return saved is None and current is None or (
            saved is not None and current is not None
            and float(saved) == float(current))

    if (len({str(row["parent_id"]) for row in rows}) != len(rows)
            or any(int(row["group"]) != group
                   or not bool(row["parent_is_seed"]) or not parent.is_seed
                   or int(row["parent_timestep"]) != int(parent.timestep)
                   or not same_number(row.get("parent_reward"), parent.value)
                   or not same_number(row.get("parent_raw_score"), parent.raw_score)
                   for group, (row, parent) in enumerate(zip(rows, parents)))):
        return
    for row, parent in zip(rows, parents):
        sampler.reassign_seed_id(parent, str(row["parent_id"]))


def _sample_step_parents(sampler, cfg, exp_dir, step_idx, *, reuse_saved=False):
    if reuse_saved and (sampler.ac1_ttt_rollouts or cfg.problem == "ac2"):
        path = Path(exp_dir) / f"step{step_idx:02d}" / f"step{step_idx:02d}.parents.json"
        rows = sorted(json.loads(path.read_text(encoding="utf-8"))["parents"],
                      key=lambda row: int(row["group"]))
        return sampler.sample_states(int(cfg.groups_per_step), step_idx=step_idx, saved_parents=rows)
    return sampler.sample_states(int(cfg.groups_per_step), step_idx=step_idx)


def _rollout_code_input(cfg, tokenizer, token_ids, response_text, prompt_text):
    if cfg.problem in {"ahc039", "ahc058"}:
        from generation.output_validation import ttt_cpp_program, ttt_response_text
        text = ttt_response_text(tokenizer, token_ids)
        return text, None if ttt_cpp_program(text) else "missing cpp block"
    if (getattr(cfg, "context_short", False)
            or getattr(cfg, "ac1_ttt_rollouts", False) or cfg.problem == "denoising"):
        block = ttt_ac1_response_code(tokenizer, token_ids)
        return block, None if block else "missing Python block"
    from generation.gen_workers import native_final_answer_scope

    final_text = native_final_answer_scope(tokenizer, token_ids, prompt_text=prompt_text)
    return final_text, coder_output_issue(response_text, final_answer_text=final_text)


# ======================================================================
# One training step
#
# Generation is streamed and each rollout's program is evaluated on a CPU
# thread pool WHILE the GPUs keep generating.
#
# AC1, AC2, and Erdős use one worker per CPU group. Other isolated tasks use
# reward_workers as the number of processes per logical CPU.
# ======================================================================


def _evaluation_pool(cfg, problem, rollout_count, step_idx, gen_pool,
                     parallel_trainer=None):
    from concurrent.futures import ThreadPoolExecutor
    from queue import Queue

    if cfg.problem in {"ahc039", "ahc058"}:
        from evaluation.ahc import get_evaluator, pool_layout
        layout = pool_layout(_isolated_evaluation_cpu_ids(cfg), cfg.local_eval_workers,
                             cfg.eval_cpus, rollout_count)
        problem._evaluator = get_evaluator(problem.cfg, cpu_ids=layout["cpu_ids"],
                                          workers=layout["workers"])
        setting_log_only(f"[step {step_idx}] AHC: {layout['workers']} candidate slots; "
                         f"150 cases/candidate share {len(layout['cpu_ids'])} CPUs")

        def evaluate(text, parent_ctx, **answer_options):
            return problem.compute_reward(text, parent_ctx, cfg.sandbox_timeout_s, **answer_options)

        return ThreadPoolExecutor(max_workers=layout["workers"]), evaluate, {
            "evaluation_isolated": True, "evaluation_workers": layout["workers"],
            "evaluation_cpu_count": len(layout["cpu_ids"]), "evaluation_processes_per_cpu": 0,
        }

    if cfg.problem == "gpu_mode":
        workers = cfg.reward_workers

        def evaluate(text, parent_ctx, **answer_options):
            return problem.compute_reward(text, parent_ctx, cfg.sandbox_timeout_s, **answer_options)

        return ThreadPoolExecutor(max_workers=workers), evaluate, {
            "evaluation_isolated": False, "evaluation_workers": workers,
            "evaluation_cpu_count": 0, "evaluation_processes_per_cpu": 0,
        }

    mixed = getattr(cfg, "evaluation_backend", "local") == "mixed"
    worker_limit = getattr(cfg, "local_eval_workers", None)
    if getattr(cfg, "os_scheduled_cpu_evaluation", False):
        cpu_count = 0
        n_reward_workers = max(1, rollout_count)
        if worker_limit is not None:
            n_reward_workers = min(n_reward_workers, worker_limit)
        if mixed:
            available = (len(_isolated_evaluation_cpu_ids(cfg)) if hasattr(os, "sched_getaffinity")
                         else (os.cpu_count() or 1))
            if worker_limit is None:
                n_reward_workers = min(n_reward_workers, available // cfg.eval_cpus)
            if not n_reward_workers or not available:
                return None, None, {"evaluation_isolated": False, "evaluation_workers": 0,
                                    "evaluation_cpu_count": 0, "evaluation_processes_per_cpu": 0}
            cpu_count = min(available, n_reward_workers * cfg.eval_cpus)
            problem.sandbox_max_cpus = cfg.eval_cpus
        def evaluate(text, parent_ctx, **answer_options):
            return problem.compute_reward(
                text, parent_ctx, cfg.sandbox_timeout_s,
                memory_limit_bytes=None, **answer_options)

        setting_log_only(
            f"[step {step_idx}] Linux-scheduled CPU evaluation: {n_reward_workers} local slots; "
            "no application-imposed process memory cap",
            flush=True)
        return ThreadPoolExecutor(max_workers=n_reward_workers), evaluate, {
            "evaluation_isolated": False,
            "evaluation_workers": n_reward_workers,
            "evaluation_cpu_count": cpu_count,
            "evaluation_processes_per_cpu": 0,
        }

    paired = getattr(cfg, "problem", None) in {"ac1", "ac2", "erdos", "circle_packing", "denoising", "hadamard", "sums_diffs"}
    allocations = (_isolated_ac1_cpu_pairs(cfg, max_workers=max(1, rollout_count)) if paired
                   else _isolated_evaluation_cpu_ids(cfg))
    if mixed and not allocations:
        return None, None, {"evaluation_isolated": True, "evaluation_workers": 0,
                            "evaluation_cpu_count": 0, "evaluation_processes_per_cpu": 0}
    cpus_per_slot = len(allocations[0]) if paired else 1
    isolated_cpu_count = len(set(allocations)) * cpus_per_slot
    isolated_processes_per_cpu = 1 if paired else int(cfg.reward_workers)
    if not paired and worker_limit is not None:
        requested = min(worker_limit, max(1, rollout_count))
        isolated_processes_per_cpu = max(isolated_processes_per_cpu, math.ceil(requested / len(allocations)))
    isolated_cpu_slots = Queue()
    # Give each CPU a slot before allowing any to host a second sandbox.
    for _layer in range(isolated_processes_per_cpu):
        for allocation in allocations:
            isolated_cpu_slots.put(allocation)
    isolated_capacity = len(allocations) * isolated_processes_per_cpu
    n_reward_workers = max(1, min(rollout_count, isolated_capacity))
    if worker_limit is not None:
        n_reward_workers = min(n_reward_workers, worker_limit)
    if cfg.problem == "denoising" and getattr(cfg, "dataset", None) == "tabula":
        reserve_evaluator_ram = nullcontext
        ram_policy = "Tabula evaluator RAM reservation disabled"
    else:
        from runtime.host_memory import GIB, HostMemoryAdmission
        host_admission = getattr(parallel_trainer, "host_memory_admission", None)
        if host_admission is None:
            host_admission = getattr(gen_pool, "host_memory_admission", None)
        if host_admission is None:
            import multiprocessing
            host_admission = HostMemoryAdmission(
                multiprocessing.get_context("spawn"), hardware_profile=getattr(cfg, "hardware_profile", "RTX6000"))
        from evaluation.optical_fiber import EVALUATION_RAM_GIB
        reservation_gib = EVALUATION_RAM_GIB if cfg.problem == "optical_fiber" else 1
        reserve_evaluator_ram = partial(host_admission.reservation, reservation_gib * GIB)
        ram_policy = ("live RAM admission is shared with model transfers and activation offload; "
                      f"RAM reservation={reservation_gib:.2f} GiB/process")
    unit = "CPU" if cpus_per_slot == 1 else "CPU pair"
    if cfg.problem == "hadamard":
        unit = f"group of {cpus_per_slot} CPUs"
    if paired:
        placement = (f"workers share {unit}s; " if len(set(allocations)) < len(allocations)
                     else f"one sandbox per exclusive {unit}; ")
    else:
        placement = (f"up to {isolated_processes_per_cpu}/CPU; each "
                     "process tree is pinned to one CPU and ")
    capture = ("stdout streamed for prompt feedback, stderr capture is bounded"
               if paired and getattr(cfg, "ac1_ttt_rollouts", False)
               else "stdout+stderr capture is bounded")
    setting_log_only(
        f"[step {step_idx}] isolated evaluation pool: "
        f"{n_reward_workers} sandbox process(es) across "
        f"{isolated_cpu_count} CPU(s), {placement}excess candidates remain queued; {ram_policy}; "
        f"no application-imposed process memory cap, {capture}")

    def pin_worker_to_pair():
        # The scoring thread and the sandbox it launches share this mask.
        pair = set(isolated_cpu_slots.get_nowait())
        os.sched_setaffinity(0, pair)
        if os.sched_getaffinity(0) != pair:
            raise RuntimeError(f"{cfg.problem} could not pin the evaluation worker to CPUs {sorted(pair)}")

    from evaluation.sandbox import initialize_worker_cpu_affinity
    reward_pool = ThreadPoolExecutor(
        max_workers=n_reward_workers,
        initializer=(pin_worker_to_pair if paired else
                     partial(initialize_worker_cpu_affinity, allocations)))

    def evaluate(text, parent_ctx, **answer_options):
        with reserve_evaluator_ram():
            cpu_id = None if paired else isolated_cpu_slots.get()
            try:
                return problem.compute_reward(
                    text, parent_ctx, cfg.sandbox_timeout_s, cpu_id=cpu_id,
                    memory_limit_bytes=None, **answer_options)
            finally:
                if cpu_id is not None:
                    isolated_cpu_slots.put(cpu_id)

    return reward_pool, evaluate, {
        "evaluation_isolated": True,
        "evaluation_workers": int(n_reward_workers),
        "evaluation_cpu_count": int(isolated_cpu_count),
        "evaluation_processes_per_cpu": int(isolated_processes_per_cpu),
    }


def _open_reward_pool(cfg, problem, rollout_count, step_idx, gen_pool,
                      parallel_trainer, *, cpu_eval_progress=None):
    from concurrent.futures import Future
    from problems.base import RewardResult

    remote = getattr(cfg, "evaluation_backend", "local") in ("nibi", "vulcan", "mixed", "shared")
    if getattr(problem, "_saved_step_pool", None) is not None:
        reward_pool = problem._saved_step_pool
        stats = {"evaluation_backend": "saved", "evaluation_isolated": True,
                 "evaluation_workers": 0, "evaluation_cpu_count": 0,
                 "evaluation_processes_per_cpu": 0}
        if not remote:
            if not reward_pool.pending_count:
                return reward_pool, None, stats
            reward_pool, evaluate, stats = _evaluation_pool(
                cfg, problem, problem._saved_step_pool.pending_count, step_idx, gen_pool, parallel_trainer)
    elif getattr(cfg, "evaluation_backend", "local") == "shared":
        from evaluation.shared_client import SharedStepPool
        evaluator = problem._shared_evaluator
        reward_pool = SharedStepPool(evaluator)
        stats = {"evaluation_backend": "shared", "evaluation_isolated": True,
                 "evaluation_workers": evaluator.capacity,
                 "evaluation_cpu_count": evaluator.cpu_count,
                 "evaluation_processes_per_cpu": 0}
    elif getattr(cfg, "evaluation_backend", "local") == "mixed":
        from evaluation.routing import EvaluationStepPool
        router = problem._nibi_evaluator
        local_pool, evaluate = None, None
        stats = {"evaluation_isolated": False, "evaluation_workers": 0,
                 "evaluation_cpu_count": 0, "evaluation_processes_per_cpu": 0}
        if cfg.evaluation["local"]:
            local_pool, evaluate, stats = _evaluation_pool(
                cfg, problem, rollout_count, step_idx, gen_pool, parallel_trainer)
        local_capacity = stats["evaluation_workers"]
        reward_pool = EvaluationStepPool(router, local_pool, evaluate, local_capacity)
        capacities = {name: evaluator.capacity for name, evaluator in router.remotes.items()}
        stats = {**stats, "evaluation_backend": "mixed", "evaluation_local_workers": local_capacity,
                 "evaluation_remote_workers": capacities,
                 "evaluation_workers": local_capacity + sum(capacities.values()),
                 "evaluation_cpu_count": stats["evaluation_cpu_count"] + sum(capacities.values()) * cfg.eval_cpus}
    elif remote:
        from evaluation.nibi import NibiStepPool
        reward_pool = NibiStepPool(problem._nibi_evaluator)
        stats = {"evaluation_backend": cfg.evaluation_backend, "evaluation_isolated": True,
                 "evaluation_workers": problem._nibi_evaluator.capacity,
                 "evaluation_cpu_count": problem._nibi_evaluator.capacity * cfg.eval_cpus,
                 "evaluation_processes_per_cpu": 0}
    else:
        reward_pool, evaluate, stats = _evaluation_pool(
            cfg, problem, rollout_count, step_idx, gen_pool, parallel_trainer)

    def submit(text, parent_ctx, final_text, format_issue, *, evaluation_id=None):
        if format_issue is not None:
            future = Future()
            future.set_result(RewardResult(
                reward=float(problem.fail_score), msg=format_issue, failure_kind="code",
                raw_score=0.0 if cfg.problem in {"ahc039", "ahc058"} else None))
            if cpu_eval_progress is not None:
                cpu_eval_progress.complete_without_worker()
            return future
        answer_options = {} if final_text is None else {"final_answer_text": final_text}
        if remote:
            return reward_pool.submit(evaluation_id, text, parent_ctx, **answer_options)
        if cpu_eval_progress is not None:
            return cpu_eval_progress.submit(reward_pool, evaluate, text, parent_ctx, **answer_options)
        return reward_pool.submit(evaluate, text, parent_ctx, **answer_options)

    return reward_pool, submit, stats


def _prepare_gpu_evaluation(backend, optimizer, cfg, problem, step_idx, count,
                            *, trainer_parked=False):
    import gc
    import torch

    if getattr(problem, "problem_type", "") == "trimul":
        raise RuntimeError("TriMul requires the trainer process to exit before evaluation")
    if trainer_parked:
        return False
    print(f"[step {step_idx}] releasing trainer memory before {count} benchmark(s); "
          "one benchmark at a time per evaluation GPU")
    try:
        torch.cuda.synchronize()
        _move_optimizer_state(optimizer, "cpu", hardware_profile=getattr(cfg, "hardware_profile", "RTX6000"))
        backend.offload_for_generation()
        gc.collect()
        torch.cuda.ipc_collect()
        torch.cuda.empty_cache()
    except Exception as exc:
        try:
            backend.restore_after_generation()
            _restore_optimizer_state_to_parameters(optimizer)
        except Exception:
            pass
        raise RuntimeError(
            "shared-GPU evaluation requires the trainer to offload before "
            "candidate benchmark evaluation, but this model/runtime "
            "cannot move the training state to CPU") from exc
    return True


def _restore_after_gpu_evaluation(backend, optimizer, step_idx):
    import gc
    import torch

    print(f"[step {step_idx}] restoring trainer after shared-GPU benchmark evaluation")
    gc.collect()
    torch.cuda.empty_cache()
    backend.restore_after_generation()
    _restore_optimizer_state_to_parameters(optimizer)
    backend.set_training_mode()


def _parent_context(parent):
    from problems.base import ParentContext

    return ParentContext(
        code=parent.code, value=parent.value if parent.value is not None else 0.0,
        raw_score=parent.raw_score, construction=parent.construction,
        observation=parent.observation, previous_raw_score=parent.previous_raw_score,
        poisson=parent.poisson,
        metrics=getattr(parent, "metrics", {}),
    )


def _parent_rollout_fields(parent, pick_info, sampler_type):
    return {
        "parent_id": parent.id,
        "parent_timestep": int(parent.timestep),
        "sampler_type": sampler_type,
        "parent_raw_score": parent.raw_score,
        "parent_value": float(parent.value) if parent.value is not None else None,
        "parent_is_seed": parent.is_seed,
        "parent_visit_count": int(pick_info.get("n", 0)),
        "parent_q_value": float(pick_info["Q"]) if pick_info.get("Q") is not None else None,
        "parent_prior": float(pick_info["P"]) if pick_info.get("P") is not None else None,
        "parent_exploration_bonus": float(pick_info["bonus"]) if pick_info.get("bonus") is not None else None,
        "parent_selection_score": float(pick_info["score"]) if pick_info.get("score") is not None else None,
        **{key: pick_info[key] for key in ("hadamard_parent_role", "hadamard_new_correlation_signature",
                                           "puct_fixed_role")
           if key in pick_info},
    }


def _step_best_candidate(states, maximize):
    raw_states = []
    for state in states:
        try:
            if math.isfinite(float(state.raw_score)):
                raw_states.append(state)
        except (TypeError, ValueError):
            continue
    if raw_states:
        choose = max if maximize else min
        return choose(raw_states, key=lambda state: float(state.raw_score))
    return max(states, key=lambda state: float(state.value) if state.value is not None else -math.inf,
               default=None)


def _print_group_rollout_stats(group, rewards, valids, response_tokens, beta=None):
    beta_label = f"  beta={beta:.9f}" if beta is not None else ""
    print(f"  group {group}: rewards min={min(rewards):.9f} "
          f"mean={np.mean(rewards):.9f} max={max(rewards):.9f}  "
          f"valid={sum(valids)}/{len(valids)}{beta_label}  "
          f"response tokens min={min(response_tokens) / 1000:.1f}k "
          f"mean={np.mean(response_tokens) / 1000:.1f}k max={max(response_tokens) / 1000:.1f}k")


def _print_rollout_totals(step, valid, total, training_examples, children, elapsed, *, overlapped=False):
    phase = ("rollout+eval+overlapped-backward wall time" if overlapped else "rollout+eval time")
    timing = f"{elapsed:.1f}s" if elapsed is not None else "unavailable"
    print(f"[step {step}] {phase}: {timing}  "
          f"training examples: {training_examples}  new children: {children}  valid={valid}/{total}",
          flush=True)


def _print_best_ever_raw(sampler, step_idx, cfg, problem, previous_best_value):
    best_raw = sampler.best_raw_state(maximize=bool(problem.maximize))
    best_seen_result = best_raw if best_raw is not None else sampler.best_state()
    if best_raw is not None:
        direction = "higher is better" if problem.maximize else "lower is better"
        best_value = float(best_raw.raw_score)
        improved = (
            previous_best_value is None
            or (best_value > previous_best_value if problem.maximize else best_value < previous_best_value)
        )
        # ``target`` is part of the problem context shown to the model.
        # ``target_print`` is deliberately display-only, so changing the SOTA
        # comparison printed here cannot leak a new target into the prompt.
        target = getattr(cfg, "target_print", getattr(problem, "target", None))
        try:
            target = float(target) if target is not None else None
        except (TypeError, ValueError):
            target = None
        beats_target = bool(
            improved and target is not None and math.isfinite(target)
            and (best_value > target if problem.maximize else best_value < target)
        )
        message = (
            f"[step {step_idx}] best-ever raw {problem.metric_name}: "
            f"{best_value:.9f} ({direction}; "
            f"reward={float(best_raw.value):.9f}, found step={best_raw.timestep})"
        )
        if problem.name in {"ahc039", "ahc058"}:
            from evaluation.ahc_reporting import format_score
            message += f" | {format_score(best_value)}"
        if beats_target:
            margin = (best_value - target if problem.maximize else target - best_value)
            if cfg.problem == "denoising":
                achievement = ("TTT BASELINE BEATEN" if problem.dataset == "ttt"
                               else "MAGIC BASELINE BEATEN")
            else:
                achievement = "CONGRATULATIONS — NEW SOTA"
            message += (f'  🏆 {achievement}! target={target:.12f}, beaten by {margin:.12f} 🏆')
            color = "\033[32m"       # dark green
        elif improved:
            message += "  ★ NEW RUN BEST"
            color = "\033[92m"       # light green
        else:
            message += "  no improvement this step"
            color = "\033[93m"       # yellow
        print(f"{color}{message}\033[0m", flush=True)
    else:
        message = (f'[step {step_idx}] best-ever raw {problem.metric_name}: unavailable')
        print(f"\033[93m{message}\033[0m", flush=True)
    if getattr(problem, "name", None) == "optical_fiber":
        from analysis.optical_metrics import optical_state_metrics, optical_report_lines
        for line in optical_report_lines(optical_state_metrics(best_raw)):
            print(f"[step {step_idx}] best-ever optical {line}", flush=True)
    return best_seen_result


def _exclude_ahc_driver_failures(group_responses, reward_futures):
    """Remove unscored infrastructure failures before reward/KL reductions."""
    skipped = 0
    for group, records in group_responses.items():
        retained_records, retained_futures = [], []
        for record, future in zip(records, reward_futures[group], strict=True):
            if future.result().metrics.get("ahc_driver_failed"):
                skipped += 1
                continue
            retained_records.append(record)
            retained_futures.append(future)
        group_responses[group] = retained_records
        reward_futures[group] = retained_futures
    return skipped


def _prepare_hinge_batch(group_results, frontier, cfg):
    """Compute one step's advantages using the frontier entering that step."""
    rewards, valid = [], []
    groups = {}
    for group_id, results in group_results.items():
        group_rewards = np.asarray([result.reward for result in results], dtype=np.float64)
        sibling, beta = compute_group_advantages(group_rewards)
        start = len(rewards)
        rewards.extend(group_rewards)
        valid.extend(result.valid for result in results)
        groups[group_id] = (sibling, beta, slice(start, len(rewards)))

    rewards = np.asarray(rewards, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    step_siblings = np.concatenate([group[0] for group in groups.values()]) if groups else np.empty(0)
    applied = hinge_advantages(
        rewards, valid, step_siblings, frontier, mode=cfg.advantage_mode,
        kappa_above=cfg.hinge2_kappa_above, kappa_below=cfg.hinge2_kappa_below)
    next_frontier = frontier
    if valid.any():
        step_best = float(rewards[valid].max())
        next_frontier = step_best if frontier is None else max(frontier, step_best)
    return {group_id: (sibling, beta, applied[rows])
            for group_id, (sibling, beta, rows) in groups.items()}, next_frontier


def train_step(backend, model, tokenizer, sampler, optimizer, step_idx: int,
               cfg, exp_dir, problem, gen_pool=None, parallel_trainer=None,
               sampling_adapter_path=None, evaluation_complete=None,
               pending_artifacts=None, *, hinge_frontier=None,
               sample_base_policy=False, reference_reset=None):
    import torch
    from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait

    from search.sampler import State
    from experiment_io import (advantage_plot_rollout,
                               load_rollout_logprobs, load_rollout_token_ids,
                               save_best_state_snapshot, save_parent_selections,
                               save_rollout, save_rollout_artifacts, save_rollout_logprobs)
    from problems.base import is_code_failure
    from generation.gen_workers import make_progress_bar, render_chat_prompt
    from training.advantage import nonconstant_reward_group_ids


    training_enabled = not bool(getattr(cfg, "no_train", False))
    if training_enabled and parallel_trainer is None:
        raise ValueError("training requires the process-distributed trainer")
    saved_step_pool = getattr(problem, "_saved_step_pool", None)
    if saved_step_pool is not None:
        pending_artifacts = saved_step_pool.rows
    local_replay = saved_step_pool is not None and cfg.evaluation_backend == "local"
    pending_evaluations = saved_step_pool.pending_count if local_replay else 0
    skipped_evaluation_count = saved_step_pool.skipped_count if local_replay else 0
    next_recovered_order = (len(saved_step_pool.rows) - pending_evaluations) if local_replay else 0
    step_t0 = time.time()
    active_advantage_mode = str(getattr(cfg, "advantage_mode", "entropic")).lower()
    hinge_mode = active_advantage_mode in HINGE_MODES
    adapter_path = None
    reference_adapter_path = None
    rollout_policy_meta = {}
    if training_enabled and getattr(cfg, "reset", False):
        if cfg.generation_backend != "vllm" or gen_pool is None:
            raise ValueError("KL reference resets require vLLM for adapter scoring")
        if reference_reset is None or sampling_adapter_path is None:
            raise ValueError("KL reference resets require the latest learner and reference state")
        if reference_reset.adapter_dir is not None:
            reference_adapter_path = str(Path(exp_dir) / reference_reset.adapter_dir)
        rollout_policy_meta = {
            "rollout_adapter": Path(sampling_adapter_path).name,
            "reference_adapter": reference_reset.adapter_dir or "base",
        }
    if gen_pool is not None and not sample_base_policy:
        if sampling_adapter_path is not None:
            adapter_path = str(sampling_adapter_path)
        elif not local_replay:
            adapter_path = _save_adapter(model, exp_dir, step_idx)

    is_trimul = getattr(problem, "problem_type", "") == "trimul"
    isolated_batch = trimul_evaluation.completed_batch(exp_dir, step_idx) if is_trimul else None
    ac1_archive = sampler.ac1_archive
    # Replay reads in group order for training. Admit children in the original
    # completion order at the batch update below so duplicates keep the same parent.
    admit_on_evaluation = sampler.upstream_archive and not local_replay
    archive_in_evaluation_order = ac1_archive or sampler.upstream_archive
    nibi_eval = getattr(cfg, "evaluation_backend", "local") in ("nibi", "vulcan", "mixed", "shared")
    parents = _sample_step_parents(sampler, cfg, exp_dir, step_idx, reuse_saved=pending_artifacts is not None)
    if step_idx == 0 and (not sampler.ac1_ttt_rollouts or pending_artifacts is not None):
        _rebind_interrupted_step_zero_selection(sampler, exp_dir, parents)
    if isolated_batch is not None or pending_artifacts is not None:
        trimul_evaluation.check_parents(exp_dir, step_idx, parents)
    print(f"\n[step {step_idx}] parents picked: {len(parents)}")
    for i, info in enumerate(sampler.last_picks_info):
        tag = "seed" if info["is_seed"] else "expanded"
        if info.get("puct_fixed_role"):
            tag += f", {info['puct_fixed_role']}"
        prior_label = ("" if info.get("selection_mode") == "uct" else f"  P={info['P']:.9f}")
        print(f"  parent {i} [{tag}]  value={info['value']:.9f}  n={info['n']}  "
              f"Q={info['Q']:.9f}{prior_label}  "
              f"bonus={info['bonus']:.9f}  score={info['score']:.9f}")

    # Save the selection event immediately. Unlike the sampler checkpoint,
    # this survives later archive pruning and also exists if generation or
    # adapter training is interrupted.
    sampler_type = ("UCTSampler" if getattr(sampler, "use_uct", False) else type(sampler).__name__)
    if not local_replay:
        save_parent_selections(exp_dir, step_idx, sampler_type, parents, sampler.last_picks_info, rollout_config=cfg)
        setting_log_only(
            f"[step {step_idx}] saved {len(parents)} selected parent(s) before "
            f"generation/training", flush=True)
    parent_fields = [_parent_rollout_fields(parent, sampler.last_picks_info[i]
                     if i < len(sampler.last_picks_info) else {}, sampler_type)
                     for i, parent in enumerate(parents)]

    # Only problems that declare it get their construction written to disk.
    save_ctor = (bool(getattr(problem, "saves_construction", False))
                 and int(getattr(cfg, "max_saved_construction", 0)) != 0)

    all_examples = []
    advantage_plot_rollouts = []
    entropic_overlap_state = None
    all_children = []
    archive_order = {}
    saved_rollouts = 0
    # ----- BUILD PROMPTS (one per parent/group) -----
    parent_ctxs = []
    base_messages = []

    if (getattr(cfg, "problem", "") == "hadamard"
            and getattr(cfg, "hadamard_failure_feedback", False) and not local_replay):
        feedback = problem.prepare_step_feedback(exp_dir, step_idx)
        print(f"[step {step_idx}] Hadamard feedback: {len(feedback['failure_patterns'])} patterns "
              f"from {feedback['total_trials']} earlier trials", flush=True)

    for parent in parents:
        if not admit_on_evaluation:
            sampler.record_expansion(parent, count=int(cfg.group_size))
        pc = _parent_context(parent)
        parent_ctxs.append(pc)
        base_messages.append(None if local_replay else problem.build_prompt(pc))

    coder_effort = getattr(cfg, "coder_reasoning_effort", None)
    if cfg.problem in {"ahc039", "ahc058"}:
        from prompts.task.ahc import render_chat
        render_prompt = lambda messages: render_chat(messages, reasoning_effort=coder_effort or "high")
    else:
        render_prompt = lambda messages: render_chat_prompt(tokenizer, messages, reasoning_effort=coder_effort)

    prompt_jobs = []
    for g, _parent in enumerate(parents):
        messages = base_messages[g]
        count = int(cfg.group_size)
        prompt_jobs.append({
            "parent_group": g,
            "messages": messages,
            "prompt_text": (None if local_replay else
                            render_prompt(messages)),
            "coder_reasoning_effort": coder_effort,
            "count": count,
        })

    batch_reference_mean = None

    group_specs = []
    for parent_group in range(len(parents)):
        group_specs.append({
            "group_id": len(group_specs),
            "parent_group": parent_group,
        })
    num_groups = len(group_specs)
    training_groups = set(range(num_groups))
    total_rollouts = num_groups * cfg.group_size

    # ----- REWARD POOL (CPU), runs concurrently with generation -----
    # compute_reward delegates the heavy work to a subprocess sandbox, so the
    # launching thread mostly waits (GIL released) and many sandboxes run in
    # parallel across cores. THREAD-SAFETY REQUIREMENT: each compute_reward call
    # must use a unique temp file/dir and must not os.chdir or mutate shared
    # state; otherwise concurrent runs corrupt each other's rewards.
    cpu_eval_progress = None
    if cfg.evaluation_gpu_id is None and not nibi_eval and (not local_replay or pending_evaluations):
        interval = getattr(cfg, "eval_progress_interval_s", DEFAULT_EVAL_PROGRESS_INTERVAL_S)
        cpu_eval_progress = CpuEvaluationProgress(step_idx, pending_evaluations or total_rollouts, interval=interval)
    reward_pool, submit_reward, evaluation_stats = _open_reward_pool(
        cfg, problem, total_rollouts, step_idx, gen_pool, parallel_trainer,
        cpu_eval_progress=cpu_eval_progress)
    # Large response/prompt files are persisted as soon as generation returns,
    # on a dedicated thread so disk I/O never blocks the generation scheduler.
    # The complete reward/advantage metadata replaces the provisional metadata
    # below after evaluation; the large text artifacts are written only once.
    rollout_io_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"rollout-save-step{step_idx}")
    rollout_io_futures = []

    # GPU evaluation shows a bar once a result arrives. CPU jobs report activity independently.
    eval_bar = None
    eval_progress_condition = threading.Condition()
    eval_progress_completed = 0
    eval_bar_closed = False
    live_best_state = sampler.best_raw_state(maximize=bool(problem.maximize))
    live_best_raw = (
        float(live_best_state.raw_score) if live_best_state is not None else None)
    best_before_evaluation = live_best_raw
    archive_errors = []

    def rollout_state(result, record):
        construction_length = None
        if sampler.construction_limits is not None:
            construction_length = len(result.construction) if result.construction is not None else 0
        child = State.make(
            timestep=step_idx, value=result.reward, code=result.code or "",
            raw_score=result.raw_score, construction=result.construction,
            observation=result.stdout, poisson=result.poisson,
            construction_length=construction_length,
            metrics=result.metrics if (problem.name in {"hadamard", "optical_fiber", "sums_diffs"}
                                       or result.metrics.get("recovered_without_construction")) else None,
        )
        return child

    def _record_evaluation_completion(_future, record=None):
        nonlocal eval_bar, eval_progress_completed, live_best_raw, next_recovered_order
        with eval_progress_condition:
            best_line = None
            if (record is not None and not _future.cancelled()
                    and _future.exception() is None):
                result = _future.result()
                live_best_raw, best_line = _advance_live_best_raw(result, live_best_raw, problem)
                evaluated_meta = _evaluated_rollout_meta(
                    record["_pending_meta"], result,
                    construction_limits=sampler.construction_limits)
                if archive_in_evaluation_order:
                    order = next_recovered_order if local_replay else eval_progress_completed
                    record["evaluation_order"] = order
                    evaluated_meta["evaluation_order"] = order
                    if local_replay:
                        next_recovered_order += 1
                if admit_on_evaluation or (ac1_archive and False):
                    try:
                        if admit_on_evaluation:
                            parent = parents[record["parent_group"]]
                            sampler.record_expansion(parent)
                            if result.valid and result.code:
                                child = rollout_state(result, record)
                                sampler.update([(child, parent)], prune=False)
                                record["_archive_state"] = child
                    except Exception as error:
                        archive_errors.append(error)
                save_future = rollout_io_pool.submit(
                    save_rollout,
                    exp_dir, step_idx, int(record["group_id"]),
                    int(record["rollout_index"]), record["text"],
                    evaluated_meta,
                    artifacts_already_saved=True,
                )
                rollout_io_futures.append(save_future)
            elif record is not None:
                # Preserve infrastructure failures without turning them into bad
                # candidate rewards. future.result() will still stop training.
                error = (RuntimeError("Evaluation cancelled") if _future.cancelled()
                         else _future.exception())
                failed_meta = dict(record["_pending_meta"], status="evaluation_failed",
                                   failure_kind="infrastructure",
                                   exception_type=type(error).__name__, msg=str(error))
                save_rollout(exp_dir, step_idx, int(record["group_id"]),
                             int(record["rollout_index"]), record["text"], failed_meta,
                             artifacts_already_saved=True)
            eval_progress_completed += 1
            try:
                if eval_bar is not None:
                    eval_bar.update(1)
                elif cpu_eval_progress is None and record is not None:
                    eval_bar = make_progress_bar(
                        total_rollouts, desc="evaluating", initial=eval_progress_completed)
            finally:
                eval_progress_condition.notify_all()
            if best_line:
                write_progress_line(f"[step {step_idx}] {best_line}")

    # Mutable records preserve streamed arrival order while vLLM reference
    # scoring fills its result concurrently with the CPU reward futures.
    group_responses = {g: [] for g in range(num_groups)}
    reward_futures = {g: [] for g in range(num_groups)}    # aligned RewardResult futures
    deferred_rollouts = []
    vllm_logprob_records = []
    queued_by_parent = {g: 0 for g in range(len(parents))}
    defer_gpu_evaluation = is_trimul or bool(getattr(cfg, "evaluation_shares_generation", False))

    def _submit_rollout(record, result=None):
        g = int(record["group_id"])
        group_responses[g].append(record)
        if result is None:
            fut = submit_reward(
                record["text"], parent_ctxs[record["parent_group"]], record["_final_answer_text"],
                record["output_format_issue"],
                evaluation_id=f"step{step_idx}-group{g}-rollout{record['rollout_index']}")
        else:
            fut = Future()
            fut.set_result(result)
        reward_futures[g].append(fut)
        record["_reward_future"] = fut
        fut.add_done_callback(
            lambda completed, rollout=record:
            _record_evaluation_completion(completed, rollout if result is None else None))
        return fut

    def _queue_rollout(job_idx, text, token_ids, behavior_logprobs=None,
                       injected_token_span=None, *, saved_meta=None):
        # Record malformed responses with the failure reward.
        token_ids = list(token_ids)
        from generation.short_context import validate_injected_span
        injected_token_span = validate_injected_span(injected_token_span, len(token_ids))
        if behavior_logprobs is not None:
            behavior_values = list(behavior_logprobs)
            behavior_logprobs = (
                behavior_values
                if len(behavior_values) == len(token_ids)
                and all(math.isfinite(float(value)) for value in behavior_values)
                else None)
        job = prompt_jobs[int(job_idx)]
        final_text, issue = _rollout_code_input(cfg, tokenizer, token_ids, text, job["prompt_text"])
        group_id = int(job["parent_group"])
        rollout_index = queued_by_parent[group_id]
        queued_by_parent[group_id] += 1
        record = {
            "job_idx": int(job_idx),
            "parent_group": group_id,
            "group_id": group_id,
            "rollout_index": rollout_index,
            "text": text,
            "_final_answer_text": final_text,
            "token_ids": token_ids,
            "behavior_logprobs": behavior_logprobs,
            "injected_token_span": injected_token_span,
            "reference_logprobs": None,
            "output_format_issue": issue,
        }
        pending_meta = {
            **rollout_policy_meta,
            "output_format_issue": record["output_format_issue"],
            "status": "evaluation_pending",
            "step": int(step_idx),
            "group": group_id,
            "parent_group": group_id,
            "rollout": rollout_index,
            "n_response_tokens": len(token_ids),
            "coder_reasoning_effort": job.get("coder_reasoning_effort"),
            "solver": "coder",
            "model_name": cfg.coder_model_name,
        }
        if hinge_mode:
            pending_meta["advantage_mode"] = active_advantage_mode
        if getattr(cfg, "context_short", False):
            pending_meta.update(
                context_short=True,
                injected_token_start=injected_token_span[0] if injected_token_span else None,
                injected_token_end=injected_token_span[1] if injected_token_span else None)
        record["_pending_meta"] = pending_meta
        if saved_meta is None:
            rollout_io_futures.append(rollout_io_pool.submit(
                save_rollout_artifacts,
                exp_dir, step_idx, group_id, rollout_index, text,
                prompt_text=job["prompt_text"],
                response_token_ids=token_ids,
                behavior_logprobs=behavior_logprobs,
                pending_meta=pending_meta,
            ))
            if nibi_eval:
                rollout_io_futures[-1].result()
        if (training_enabled and cfg.generation_backend == "vllm" and token_ids):
            vllm_logprob_records.append(record)
        if local_replay and saved_meta.get("status") == "evaluated":
            from evaluation.resume import saved_ac2_result, saved_ahc_result, saved_denoising_result
            record["evaluation_order"] = saved_meta["evaluation_order"]
            restore_result = {"ac2": saved_ac2_result, "ahc039": saved_ahc_result,
                              "ahc058": saved_ahc_result}.get(cfg.problem, saved_denoising_result)
            _submit_rollout(record, restore_result(saved_meta, final_text))
        elif defer_gpu_evaluation:
            deferred_rollouts.append(record)
        else:
            _submit_rollout(record)
        return record

    # ----- ROLLOUTS (streamed) + dispatch rewards as each rollout lands -----
    rollout_t0 = time.time()
    evaluation_trainer_offloaded = False
    coder_phase_complete = False
    try:
        try:
            if isolated_batch is not None or pending_artifacts is not None:
                saved_rows = (isolated_batch["candidates"] if isolated_batch is not None
                              else [item["meta"] for item in pending_artifacts])
                for row in saved_rows:
                    if row.get("rollout_adapter") != rollout_policy_meta.get("rollout_adapter"):
                        raise RuntimeError(f"Saved rollout belongs to a different sampling policy at step {step_idx}")
                    if row.get("reference_adapter") != rollout_policy_meta.get("reference_adapter"):
                        raise RuntimeError(f"Saved rollout has a different KL reference at step {step_idx}")
                    group = int(row["group"])
                    path, text, prompt = trimul_evaluation.read_rollout(exp_dir, step_idx, row)
                    index = queued_by_parent[group]
                    if int(row["rollout"]) != index:
                        raise RuntimeError(f"Unexpected saved rollout order: {path}")
                    if index == 0:
                        prompt_jobs[group]["prompt_text"] = prompt
                    elif prompt != prompt_jobs[group]["prompt_text"]:
                        raise RuntimeError(f"Inconsistent saved prompt: {path}")
                    behavior_path = path.with_suffix(".behavior_logprobs.zlib")
                    if bool(row.get("context_short", False)) != bool(getattr(cfg, "context_short", False)):
                        raise RuntimeError(f"Saved rollout context_short differs from this launch: {path}")
                    if local_replay and cfg.problem in {"ahc039", "ahc058"}:
                        from evaluation.resume import skipped_ahc_evaluation
                        if skipped_ahc_evaluation(row):
                            queued_by_parent[group] += 1
                            continue
                    span = ((row["injected_token_start"], row["injected_token_end"])
                            if row.get("injected_token_start") is not None else None)
                    record = _queue_rollout(
                        group, text, load_rollout_token_ids(path.with_suffix(".tokens.zlib")),
                        load_rollout_logprobs(behavior_path) if behavior_path.is_file() else None,
                        span,
                        saved_meta=row)
                    if local_replay:
                        reference_path = path.with_suffix(".reference_logprobs.zlib")
                        if reference_path.is_file():
                            record["reference_logprobs"] = load_rollout_logprobs(reference_path)
                    if isolated_batch is not None:
                        if (record["_final_answer_text"] != row["final_answer"]
                                or record["output_format_issue"] != row["format_issue"]):
                            raise RuntimeError(f"Restored TriMul answer scope differs from {path}")
                        if row["has_reference_logprobs"]:
                            record["reference_logprobs"] = load_rollout_logprobs(
                                path.with_suffix(".reference_logprobs.zlib"))
                if local_replay:
                    print(f"[step {step_idx}] restored {len(saved_rows)} rollouts; "
                          f"reusing {len(saved_rows) - pending_evaluations - saved_step_pool.skipped_count} evaluations, "
                          f"skipping {saved_step_pool.skipped_count} infrastructure failures, "
                          f"running {pending_evaluations} missing evaluations. Skipping generation.", flush=True)
                else:
                    print(f"[step {step_idx}] restored {len(saved_rows)} saved coder rollouts", flush=True)
            generate_remaining = isolated_batch is None and (pending_artifacts is None or nibi_eval)
            remaining_counts = [job["count"] - queued_by_parent[job["parent_group"]]
                                for job in prompt_jobs]
            seed_epoch = sum(queued_by_parent.values()) if nibi_eval else 0
            if generate_remaining and any(remaining_counts) and gen_pool is not None:
                generation_options = {
                    "prompts_by_group": [job["prompt_text"] for job in prompt_jobs],
                    "group_size": cfg.group_size,
                    "counts_by_group": remaining_counts,
                    "adapter_path": adapter_path,
                    "max_new_tokens": cfg.max_new_tokens,
                    "temperature": cfg.temperature,
                    "top_p": cfg.top_p,
                    "top_k": getattr(cfg, "sampling_top_k", None),
                    "min_p": getattr(cfg, "sampling_min_p", None),
                    "step_idx": step_idx,
                    "full_policy_sampling": True,
                    "context_short": getattr(cfg, "context_short", False),
                }
                if getattr(cfg, "phase1_context", None) is not None:
                    # Only tasks with their own TTT phase-1 budget pass one.
                    generation_options["phase1_context"] = cfg.phase1_context
                if cfg.generation_backend == "vllm":
                    generation_options["return_logprobs"] = training_enabled
                if seed_epoch:
                    generation_options["seed_epoch"] = seed_epoch
                if sample_base_policy:
                    generation_options["base_policy_only"] = True
                for job_idx, job_results in gen_pool.iter_group_jobs(**generation_options):
                    for result in job_results:
                        text, token_ids = result[:2]
                        behavior_logprobs = (result[2] if len(result) > 2 else None)
                        span = result[3] if len(result) > 3 else None
                        _queue_rollout(job_idx, text, token_ids, behavior_logprobs, span)
            elif generate_remaining and any(remaining_counts):
                # In-process generation uses cross-prompt micro-batches rather
                # than draining one parent at a time. Ordinary CPU verification
                # overlaps later batches; one-card GPU-mode verification waits.
                backend.set_inference_mode()
                cap_state = {"value": int(getattr(cfg, '_local_generation_cap', 0) or 0)}

                def _seed_local_generation(seed_step):
                    if cfg.deterministic:
                        torch.manual_seed((int(cfg.seed) * 1_000_003 + int(seed_step) * 1009 + 13
                                           + seed_epoch * 32_452_843) % (2**31 - 1))

                _seed_local_generation(step_idx)
                gen_bar = make_progress_bar(total_rollouts, desc="rollouts")
                try:
                    for job_idx, responses in generate_prompt_jobs(
                            model, tokenizer,
                            [job["prompt_text"] for job in prompt_jobs],
                            remaining_counts, cfg,
                            cap_state=cap_state):
                        for result in responses:
                            _queue_rollout(job_idx, *result)
                        gen_bar.update(len(responses))
                    cfg._local_generation_cap = int(cap_state["value"])
                finally:
                    gen_bar.close()

            incomplete = {group: count for group, count in queued_by_parent.items()
                          if count != int(cfg.group_size)}
            if incomplete:
                raise RuntimeError(
                    f"expected {int(cfg.group_size)} planned rollouts per parent; got {incomplete}")
            if isolated_batch is None and pending_artifacts is None:
                print(f"[step {step_idx}] coder generation complete: {total_rollouts} rollouts", flush=True)

            # CPU reward processes were submitted as each rollout arrived and
            # continue running here. Keep vLLM awake and use that same interval
            # to score the same tokens under the frozen KL reference.
            if isolated_batch is None and cfg.generation_backend == "vllm" and vllm_logprob_records:
                scoring_started = time.time()
                eval_done_before = sum(future.done() for futures in reward_futures.values() for future in futures)
                same_snapshot = reference_adapter_path is not None and adapter_path == reference_adapter_path
                if cfg.kl_penalty_coef and same_snapshot:
                    # First rollout after promotion: identical policies. Reusing
                    # the sampled scores avoids prefill/decode roundoff in KL.
                    for record in vllm_logprob_records:
                        record["reference_logprobs"] = record["behavior_logprobs"]
                elif cfg.kl_penalty_coef:
                    prompt_token_ids = {}
                    score_pairs = []
                    missing_reference = [record for record in vllm_logprob_records
                                         if record["reference_logprobs"] is None]
                    for record in missing_reference:
                        job_idx = record["job_idx"]
                        if job_idx not in prompt_token_ids:
                            prompt_token_ids[job_idx] = tokenizer(prompt_jobs[job_idx]["prompt_text"]).input_ids
                        score_pairs.append((prompt_token_ids[job_idx], record["token_ids"]))
                    reference_scores = (gen_pool.score_token_logprobs(
                        score_pairs, adapter_path=reference_adapter_path, show_progress=True, require_complete=True)
                        if score_pairs else [])
                    for record, values in zip(missing_reference, reference_scores, strict=True):
                        record["reference_logprobs"] = values
                        path = trimul_evaluation.rollout_path(exp_dir, step_idx, {
                            "group": record["group_id"], "rollout": record["rollout_index"]})
                        save_rollout_logprobs(path.with_suffix(".reference_logprobs.zlib"), values)
                behavior_count = sum(record["behavior_logprobs"] is not None for record in vllm_logprob_records)
                reference_count = sum(record["reference_logprobs"] is not None for record in vllm_logprob_records)
                eval_done_after = sum(future.done() for futures in reward_futures.values() for future in futures)
                reference_label = (
                    f'{reference_count}/{len(vllm_logprob_records)}')
                setting_log_only(
                    f"[step {step_idx}] vLLM logprobs: rollout "
                    f"{behavior_count}/{len(vllm_logprob_records)}, "
                    f"reference {reference_label} in "
                    f"{time.time() - scoring_started:.1f}s "
                    f"(CPU evaluations completed during scoring: {eval_done_before}->{eval_done_after})",
                    flush=True)

            coder_phase_complete = True
        finally:
            if gen_pool is not None and getattr(gen_pool, "sequential", False):
                immediate_restore = bool(
                    (coder_phase_complete and training_enabled and (not defer_gpu_evaluation) and hasattr(gen_pool, 'release_for_training')))
                if immediate_restore:
                    gen_pool.release_for_training(parallel_trainer)
                else:
                    gen_pool.release()

        if is_trimul and isolated_batch is None:
            for write in rollout_io_futures:
                write.result()
            candidates = []
            for record in deferred_rollouts:
                reference = record["reference_logprobs"]
                row = {
                    **rollout_policy_meta,
                    "group": record["group_id"], "rollout": record["rollout_index"],
                    "final_answer": record["_final_answer_text"],
                    "format_issue": record["output_format_issue"],
                    "has_reference_logprobs": reference is not None,
                }
                if getattr(cfg, "context_short", False):
                    row.update({key: record["_pending_meta"][key] for key in
                                ("context_short", "injected_token_start", "injected_token_end")})
                if reference is not None:
                    path = trimul_evaluation.rollout_path(exp_dir, step_idx, row)
                    save_rollout_logprobs(path.with_suffix(".reference_logprobs.zlib"), reference)
                candidates.append(row)
            trimul_evaluation.request_batch(exp_dir, step_idx, problem, cfg.sandbox_timeout_s, candidates, previous_best_raw=live_best_raw, rollout_seconds=time.time() - rollout_t0, **{})

        if isolated_batch is not None:
            for row, record in zip(isolated_batch["candidates"], deferred_rollouts):
                path = trimul_evaluation.rollout_path(exp_dir, step_idx, row)
                _submit_rollout(record, trimul_evaluation.load_result(
                    path, record["text"], record["_final_answer_text"]))
        elif deferred_rollouts:
            evaluation_trainer_offloaded = _prepare_gpu_evaluation(
                backend, optimizer, cfg, problem, step_idx, len(deferred_rollouts),
                trainer_parked=((not training_enabled and cfg.generation_backend == 'vllm' and getattr(gen_pool, 'sequential', False))))
            for record in deferred_rollouts:
                _submit_rollout(record)

        all_futs = [f for g in range(num_groups) for f in reward_futures[g]]
        try:
            if cfg.problem in {"ahc039", "ahc058"}:
                skipped_evaluation_count += _exclude_ahc_driver_failures(group_responses, reward_futures)
                if skipped_evaluation_count:
                    print(f"[step {step_idx}] excluding {skipped_evaluation_count} unscored driver failures "
                          "from reward advantages, KL centering, and training", flush=True)
                if not any(reward_futures.values()):
                    raise RuntimeError("AHC has no completed evaluations to train on; saved rollouts were preserved")
            if training_enabled and True:
                # Upstream filters raw rewards before advantages and the batch KL center.
                training_groups = nonconstant_reward_group_ids({
                    g: [float(future.result().reward) for future in reward_futures[g]]
                    for g in range(num_groups) if reward_futures[g]
                })
                print(f"[step {step_idx}] reward-group filter retained "
                      f"{len(training_groups)}/{num_groups} groups for training", flush=True)
            if training_enabled and cfg.generation_backend == 'vllm':
                scored_records = [record for g in range(num_groups) for record in group_responses[g]
                                  if g in training_groups and record["token_ids"]]
                if any(record["behavior_logprobs"] is None for record in scored_records):
                    raise RuntimeError(f"{active_advantage_mode} training requires the original sampler logprobs for every response")
                if cfg.kl_penalty_coef:
                    batch_reference_mean = reference_logprob_mean(
                        (len(record["token_ids"]), record["behavior_logprobs"], record["reference_logprobs"],
                         record.get("injected_token_span"))
                        for record in scored_records)

            # Group filtering and the KL center require all rewards first.
            # Backward can still overlap artifact processing; the update waits
            # for the rollout persistence barrier below.
            entropic_overlap_eligible = bool(
                active_advantage_mode == "entropic"
                and training_enabled
                and cfg.generation_backend == "vllm"
                and not deferred_rollouts
                and not evaluation_trainer_offloaded
            )
            if entropic_overlap_eligible:
                overlap_prompt_ids = {}
                try:
                    for group_id in sorted(training_groups):
                        prepared = _prepare_entropic_overlap_group(
                            tokenizer, group_id,
                            group_responses[group_id],
                            reward_futures[group_id], prompt_jobs,
                            overlap_prompt_ids,
                            reference_logprob_mean=batch_reference_mean)
                        if prepared:
                            if entropic_overlap_state is None:
                                entropic_overlap_state = parallel_trainer.begin_entropic_overlap(cfg, step_idx)
                            queued = parallel_trainer.queue_entropic_overlap(prepared)
                            print(f"[step {step_idx}] entropic overlap: group {group_id}; "
                                  f"queued {queued} examples after reward-group filtering", flush=True)

                    if entropic_overlap_state is not None:
                        parallel_trainer.seal_entropic_overlap()
                        print(
                            f"[step {step_idx}] entropic overlap queued "
                            f"{entropic_overlap_state['queued_examples']} "
                            "examples "
                            f"(old logprobs "
                            f"{entropic_overlap_state['supplied_old']}/"
                            f"{entropic_overlap_state['queued_examples']}, "
                            f"reference "
                            f"{entropic_overlap_state['supplied_reference']}/"
                            f"{entropic_overlap_state['queued_examples']}); "
                            "backward continues while rollout "
                            "artifacts are processed; optimizer step deferred",
                            flush=True,
                        )
                except Exception as error:
                    if entropic_overlap_state is not None:
                        parallel_trainer.finish_entropic_overlap(
                            cfg, step_idx,
                            entropic_overlap_state["queued_examples"],
                            apply_update=False)
                    elif not parallel_trainer._workers_idle:
                        # A restore/start failure can leave the distributed
                        # process group unusable; an ordinary retry on that same
                        # trainer would deadlock rather than provide a fallback.
                        raise
                    for responses in group_responses.values():
                        for record in responses:
                            record.pop("_entropic_overlap_example", None)
                    entropic_overlap_state = None
                    print(
                        f"[warn] entropic training/artifact overlap was "
                        f"disabled for this step ({type(error).__name__}: "
                        f"{error}); falling back to the unchanged "
                        "post-evaluation update",
                        flush=True,
                    )

            # If training finished first, wait only for the remaining reward
            # tail. If rewards finished first, this returns immediately.  Do
            # not consume exceptions here: the aligned per-group result() call
            # below remains the single place that reports reward failures.
            wait(all_futs)
            with eval_progress_condition:
                eval_progress_condition.wait_for(lambda: eval_progress_completed >= len(all_futs))
            if archive_errors:
                raise archive_errors[0]
        finally:
            if eval_bar is not None:
                eval_bar.close()
                eval_bar_closed = True
    finally:
        reward_pool.shutdown(wait=True)
        if cpu_eval_progress is not None:
            cpu_eval_progress.close()
        rollout_io_pool.shutdown(wait=True)
        if eval_bar is not None and not eval_bar_closed:
            eval_bar.close()
        if evaluation_trainer_offloaded:
            _restore_after_gpu_evaluation(backend, optimizer, step_idx)

    # Surface an unlikely disk failure before constructing the checkpoint.
    # In the normal path every write completed concurrently with generation or
    # evaluation, so this is only a non-blocking correctness barrier.
    for save_future in rollout_io_futures:
        save_future.result()

    # ----- SCORE + ADVANTAGE + SAVE + COLLECT TRAINING EXAMPLES -----
    step_valid_count = 0
    step_rollout_count = 0
    step_code_failure_count = 0
    prompt_ids_by_job = {}

    if hinge_mode:
        hinge_results = {
            group_id: [future.result() for _, future in zip(responses, reward_futures[group_id], strict=True)]
            for group_id, responses in group_responses.items()
        }
        hinge_labels, hinge_frontier_after = _prepare_hinge_batch(hinge_results, hinge_frontier, cfg)

    for group_spec in group_specs:
        g = int(group_spec["group_id"])
        parent_group = int(group_spec["parent_group"])
        parent = parents[parent_group]
        responses = group_responses[g]          # streamed mutable rollout records
        futs = reward_futures[g]                 # aligned RewardResult futures

        outs = hinge_results[g] if hinge_mode else [futs[index].result() for index in range(len(responses))]
        rewards = [res.reward for res in outs]
        codes = [res.code or '' for res in outs]
        valids = [res.valid for res in outs]

        rewards_np = np.array(rewards, dtype=np.float64)
        if rewards_np.size == 0:
            print(f"  group {g}: no rollouts returned; no update for this group")
            continue
        adv_mode = active_advantage_mode
        if hinge_mode:
            ttt_advantages, ttt_adaptive_beta, advantages = hinge_labels[g]
        else:
            ttt_advantages, ttt_adaptive_beta = compute_group_advantages(rewards_np)
            advantages = ttt_advantages
        adv_scale = (ttt_adaptive_beta)
        ttt_sibling_max = float(rewards_np.max())
        constant = bool(np.all(rewards_np == rewards_np[0]))

        step_valid_count += sum(valids)
        step_rollout_count += len(valids)
        step_code_failure_count += sum(is_code_failure(res) for res in outs)

        _print_group_rollout_stats(g, rewards_np, valids,
                                   [len(record["token_ids"]) for record in responses], beta=adv_scale)

        # Save every rollout (response + meta) to disk for debugging
        for r_idx, record in enumerate(responses):
            text = record["text"]
            token_ids = record["token_ids"]
            job_idx = record["job_idx"]
            res = outs[r_idx]
            job = prompt_jobs[job_idx]
            artifact_rollout_index = int(record.get("rollout_index", r_idx))
            if artifact_rollout_index != r_idx and not skipped_evaluation_count:
                raise RuntimeError(
                    f"rollout persistence order changed for group {g}: "
                    f"generated index {artifact_rollout_index}, final index "
                    f"{r_idx}")
            # Allocate a durable ID even for invalid/duplicate candidates. A
            # valid candidate uses this exact State object in sampler.update,
            # so a child selected in a later step links back to this rollout.
            child = record.get("_archive_state") or rollout_state(res, record)
            archive_eligible = bool(valids[r_idx] and codes[r_idx])
            if archive_eligible:
                all_children.append((child, parent))
                if archive_in_evaluation_order:
                    archive_order[child.id] = record["evaluation_order"]
            meta = {
                **rollout_policy_meta,
                "output_format_issue": record["output_format_issue"],
                "step": step_idx,
                "group": g,
                "parent_group": parent_group,
                "rollout": artifact_rollout_index,
                "node_id": child.id,
                **parent_fields[parent_group],
                "reward": float(rewards[r_idx]),
                "raw_score": (float(res.raw_score) if res.raw_score is not None else None),
                "poisson": res.poisson,
                "solver": "coder",
                "model_name": cfg.coder_model_name,
                "valid": bool(valids[r_idx]),
                "parsed": bool(res.parsed),
                "ran": bool(res.ran),
                "msg": res.msg,
                "failure_kind": res.failure_kind,
                **_rollout_advantage_fields(
                    advantages[r_idx], ttt_advantage=ttt_advantages[r_idx],
                    ttt_sibling_max=ttt_sibling_max,
                    ttt_adaptive_beta=ttt_adaptive_beta,
                    parent_raw_score=parent.raw_score),
                "beta": adv_scale,
                "advantage_mode": adv_mode,
                "advantage_scale": adv_scale if adv_scale is not None and math.isfinite(adv_scale) else None,
                "n_response_tokens": len(token_ids),
                "coder_reasoning_effort": job.get("coder_reasoning_effort"),
                "sandbox_stdout": _saved_evaluator_output(res.stdout),
                "archive_eligible": archive_eligible,
                # The solution itself, and the one it started from. Neither is
                # recoverable afterwards: `construction` lives only in the
                # in-memory sampler State, and a mid-run rollout's parent array
                # is gone by the time anyone wants to plot it. Saving the result
                # means reproducing a figure needs no re-execution at all, which
                # also sidesteps programs that are stochastic or wall-clock
                # bounded and therefore cannot replay identically.
                "construction": (_as_float_list(getattr(res, "construction", None), cfg.max_saved_construction)
                                 if save_ctor else None),
                "parent_construction": (_as_float_list(
                    getattr(parent, "construction", None),
                    cfg.max_saved_construction) if save_ctor else None),
                "seed": int(cfg.seed),
            }
            if archive_in_evaluation_order:
                meta["evaluation_order"] = record["evaluation_order"]
            if local_replay or cfg.problem == "ac2":
                # Keep the batch replayable if training stops before the checkpoint advances.
                meta["status"] = "evaluated"
            if res.geometry is not None:
                meta["geometry"] = json.dumps(res.geometry, allow_nan=False)
            meta.update(res.metrics)
            meta["included_in_policy_batch"] = bool(training_enabled and g in training_groups and token_ids)
            if getattr(cfg, "context_short", False):
                meta.update({key: record["_pending_meta"][key] for key in
                             ("context_short", "injected_token_start", "injected_token_end")})
            if sampler.construction_limits is not None:
                meta.update(_archive_construction_metadata(res, sampler.construction_limits))
            save_rollout(exp_dir, step_idx, g, artifact_rollout_index,
                         text, meta,
                         prompt_text=job["prompt_text"],
                         artifacts_already_saved=True)
            advantage_plot_rollouts.append(advantage_plot_rollout(meta))
            saved_rollouts += 1

        # Retained zero task advantages still receive the reference-KL correction.
        for r_idx, (record, adv) in enumerate(zip(responses, advantages)):
            token_ids = record["token_ids"]
            job_idx = record["job_idx"]
            if not training_enabled or g not in training_groups:
                continue
            if len(token_ids) == 0:
                continue
            prepared = (record.get("_entropic_overlap_example"))
            res = outs[r_idx]
            if prepared is not None:
                prepared_advantage = prepared.get("advantage")
                # Streamed and full-batch reductions can differ by float64 roundoff.
                if (prepared_advantage is not None and not math.isclose(
                        float(prepared_advantage), float(adv),
                        rel_tol=1e-12, abs_tol=1e-12)):
                    prepared["_overlap_label_mismatch"] = True
                prepared.update({
                    "advantage": float(adv),
                    "reward_constant": constant,
                })
                all_examples.append(prepared)
                continue
            if job_idx not in prompt_ids_by_job:
                prompt_ids_by_job[job_idx] = tokenizer(
                    prompt_jobs[job_idx]["prompt_text"],
                    return_tensors="pt").input_ids.to(model.device)
            response_ids = torch.tensor([token_ids], device=model.device)
            behavior_values = record["behavior_logprobs"]
            reference_values = record["reference_logprobs"]
            behavior_logprobs = (
                torch.tensor(behavior_values, dtype=torch.float32, device=model.device)
                if behavior_values is not None
                and len(behavior_values) == len(token_ids) else None)
            reference_logprobs = (
                torch.tensor(reference_values, dtype=torch.float32, device=model.device)
                if reference_values is not None
                and len(reference_values) == len(token_ids) else None)
            example = {
                "prompt_ids": prompt_ids_by_job[job_idx],
                "response_ids": response_ids,
                "advantage": float(adv),
                "behavior_logprobs": behavior_logprobs,
                "injected_token_span": record.get("injected_token_span"),
                "reference_logprobs": reference_logprobs,
                "reward_constant": constant,
                "group_id": g,
                "rollout_index": record.get("rollout_index", r_idx),
                "prompt_job_id": job_idx,
            }
            example["reference_logprob_mean"] = batch_reference_mean
            example["_overlap_key"] = (g, record.get("rollout_index", r_idx))
            all_examples.append(example)

    # Persistence barrier: every response/prompt/meta file is on disk before the
    # optimizer can mutate the adapter. Streamed entropic training
    # may already have accumulated exact gradients during
    # CPU evaluation, but their single update is deliberately deferred until
    # this barrier.
    # stepXX.summary.json remains the completion marker and is written only
    # after the adapter/checkpoint.
    save_suffix = ("with training disabled" if not training_enabled else "before adapter update")
    setting_log_only(
        f'[step {step_idx}] saved {saved_rollouts} rollout .txt/.meta.json pairs {save_suffix}', flush=True)

    valid_fraction = (step_valid_count / step_rollout_count if step_rollout_count else 0.0)
    code_valid_fraction = (1.0 - step_code_failure_count / step_rollout_count if step_rollout_count else 1.0)


    rollout_time = time.time() - rollout_t0
    if isolated_batch is not None:
        rollout_time += isolated_batch["scoring"]["rollout_seconds"] + isolated_batch["evaluation_seconds"]
    _print_rollout_totals(
        step_idx, step_valid_count, step_rollout_count,
        len(all_examples) if training_enabled else "disabled", len(all_children), rollout_time,
        overlapped=((entropic_overlap_state is not None or False)),
    )

    # Keep the previous raw optimum so the status line can distinguish a new
    # run best from a step that merely repeats the best-ever value.
    previous_best_value = best_before_evaluation

    # Update archive
    if archive_in_evaluation_order:
        all_children.sort(key=lambda entry: archive_order[entry[0].id])
    if admit_on_evaluation:
        sampler.flush()
    else:
        sampler.update(all_children)

    # Keep the best valid candidate produced by this exact step separate from
    # the cumulative best. ``all_children`` still contains candidates removed
    # later by deduplication or archive caps, so the per-step result reflects
    # what was actually evaluated rather than only what survived the archive.
    step_states = [child for child, _parent in all_children]
    step_best_result = _step_best_candidate(step_states, problem.maximize)
    step_best_raw_score = (
        float(step_best_result.raw_score)
        if step_best_result is not None and step_best_result.raw_score is not None else None)

    best_seen_result = _print_best_ever_raw(sampler, step_idx, cfg, problem, previous_best_value)

    trimul_report = None
    if is_trimul:
        trimul_report = trimul_reporting.step_statistics(exp_dir, step_idx, step_best_result, best_seen_result)
        trimul_reporting.print_statistics(step_idx, "step best", trimul_report["step_best"])
        trimul_reporting.print_statistics(step_idx, "best ever", trimul_report["best_seen"])

    best_snapshot_path = save_best_state_snapshot(
        exp_dir, step_idx, best_seen_result,
        metric_name=str(problem.metric_name), maximize=bool(problem.maximize),
        construction=(
            _as_float_list(getattr(best_seen_result, "construction", None), cfg.max_saved_construction)
            if (best_seen_result is not None and getattr(problem, "saves_construction", False))
            else None),
    )
    if evaluation_complete is not None:
        evaluation_complete(step_idx)

    if entropic_overlap_state is not None:
        actual_keys = {
            example.get("_overlap_key") for example in all_examples
            if example.get("_overlap_key") is not None
        }
        advantages_complete = all(math.isfinite(float(example["advantage"])) for example in all_examples)
        advantages_match = not any(example.get("_overlap_label_mismatch", False) for example in all_examples)
        expected_keys = entropic_overlap_state["scheduled_keys"]
        if (actual_keys != expected_keys or not advantages_complete or not advantages_match):
            parallel_trainer.finish_entropic_overlap(
                cfg, step_idx,
                entropic_overlap_state["queued_examples"],
                apply_update=False)
            print(
                f"[warn] discarded streamed entropic gradients because the "
                f"final training set changed ({len(actual_keys)}/"
                f"{len(expected_keys)} records); using the unchanged "
                "post-evaluation update",
                flush=True,
            )
            entropic_overlap_state = None


    step_stats = {
        **rollout_policy_meta,
        "best_seen_snapshot": (str(Path(best_snapshot_path).relative_to(exp_dir))
                               if best_snapshot_path is not None else None),
        "planned_rollouts": total_rollouts,
        "unscored_evaluations_skipped": skipped_evaluation_count,
        "advantage_plot_rollouts": advantage_plot_rollouts,
        "result_metric_name": str(problem.metric_name),
        "result_maximize": bool(problem.maximize),
        "step_best_raw_score": step_best_raw_score,
        "step_best_reward": (
            float(step_best_result.value)
            if (step_best_result is not None and step_best_result.value is not None) else None),
        "best_seen_raw_score": (
            float(best_seen_result.raw_score)
            if (best_seen_result is not None and best_seen_result.raw_score is not None)
            else None),
        "best_seen_reward": (
            float(best_seen_result.value)
            if (best_seen_result is not None and best_seen_result.value is not None)
            else None),
        "best_seen_step": (int(best_seen_result.timestep) if best_seen_result is not None else None),
        "valid_fraction": float(valid_fraction),
        "code_valid_fraction": float(code_valid_fraction),
        **evaluation_stats,
    }
    if problem.name in {"ahc039", "ahc058"}:
        from evaluation.ahc_reporting import step_totals
        step_stats.update(step_totals(step_stats))
    if trimul_report is not None:
        step_stats["trimul_reporting"] = trimul_report
        step_stats["trimul_reporting_seconds"] = isolated_batch.get("reporting_seconds", 0.0)
    if problem.name == "optical_fiber":
        from analysis.optical_metrics import optical_state_metrics, optical_report_lines
        step_stats["optical_reporting"] = {
            "step_best": optical_state_metrics(step_best_result),
            "best_seen": optical_state_metrics(best_seen_result),
        }
        for line in optical_report_lines(step_stats["optical_reporting"]["step_best"]):
            print(f"[step {step_idx}] step-best optical {line}", flush=True)
    if hinge_mode:
        step_stats["hinge_frontier_before"] = hinge_frontier
        step_stats["hinge_frontier_after"] = hinge_frontier_after
    if active_advantage_mode == "hinge2":
        step_stats["hinge2_kappa_above"] = cfg.hinge2_kappa_above
        step_stats["hinge2_kappa_below"] = cfg.hinge2_kappa_below
    step_stats["reference_kl_mean"] = batch_reference_mean


    if not training_enabled:
        step_stats["training_disabled"] = True
        step_stats["training_seconds"] = 0.0
        disabled_reason = str(getattr(cfg, "_training_disabled_reason", "--no-train"))
        print(f"[step {step_idx}] training disabled ({disabled_reason}); "
              "skipping training-only logprobs, backward, and optimizer update",
              flush=True)
        return step_stats

    if not all_examples:
        print(f"[step {step_idx}] no usable training examples")
        return step_stats


    # ----- TRAIN STEP -----
    print(f'[step {step_idx}] starting adapter training; rollout artifacts are already on disk', flush=True)
    if entropic_overlap_state is not None:
        step_stats.update(parallel_trainer.finish_entropic_overlap(
            cfg, step_idx, len(all_examples), apply_update=True))
        entropic_overlap_state = None
    else:
        step_stats.update(parallel_trainer.train_policy(all_examples, cfg, step_idx))
    best = (sampler.best_raw_state(maximize=bool(problem.maximize)) or sampler.best_state())
    if best is not None:
        raw = f" raw={best.raw_score:.9f}" if best.raw_score is not None else ""
        if problem.name in {"ahc039", "ahc058"}:
            from evaluation.ahc_reporting import format_score
            raw = f" {format_score(best.raw_score)}"
        print(f"[step {step_idx}] best so far: value={best.value:.9f}{raw}  "
              f"(step total {time.time() - step_t0:.1f}s, "
              f"archive={sampler.archive_size()})")
    return step_stats


# ======================================================================
# Main
# ======================================================================
class _H100GenerationHandoffMemoryError(RuntimeError):
    pass


def _require_h100_generation_memory(cfg, gpu_ids):
    from generation.gen_workers import VLLM_STARTUP_FREE_MARGIN_GIB
    from runtime.gpu_runtime import _minimum_vllm_gib_per_gpu, query_gpu_memory

    parallel_size = int(cfg.vllm_tensor_parallel_size) * int(cfg.vllm_pipeline_parallel_size)
    reserve = max(VLLM_STARTUP_FREE_MARGIN_GIB, float(cfg.vllm_runtime_reserve_gib))
    required = _minimum_vllm_gib_per_gpu(vars(cfg), cfg.coder_model_name, parallel_size) + reserve
    inventory = query_gpu_memory()
    deficits = [f"GPU {gpu}: {inventory[gpu].free_gib:.1f} GiB free"
                for gpu in gpu_ids
                if gpu in inventory and inventory[gpu].free_gib + 0.25 < required]
    if deficits:
        raise _H100GenerationHandoffMemoryError(
            f"H100 handoff needs {required:.1f} GiB per GPU for vLLM weights, "
            "KV cache, and runtime workspace. " + ", ".join(deficits))


def main():
    with ExitStack() as run_resources, ExitStack() as trainer_startup:
        return _main(trainer_startup, run_resources)


def _main(trainer_startup, run_resources):
    _install_console_timestamps()
    terminal_log = _install_terminal_log()
    from builtins import print as console_print
    from diagnostics.startup_logs import StartupLog, print_dashboard
    startup_log = StartupLog()
    with startup_log.capture():
        cfg, merged = load_config()
        finish_pending_step = merged.pop("_finish_pending_step", False)
        resume_pending_evaluations = merged.pop("_resume_pending_evaluations", False)
        if resume_pending_evaluations and (cfg.problem != "denoising" or cfg.evaluation_backend != "local"):
            raise ValueError("--resume-pending-evaluations requires local denoising")
        local_replay = finish_pending_step and cfg.evaluation_backend == "local"
        if local_replay and (cfg.problem not in {"denoising", "ac2", "ahc039", "ahc058"} or cfg.no_train):
            raise ValueError("Local --finish-pending-step requires denoising, AC2, or AHC with training enabled")
        from runtime.gpu_runtime import GPU_PROBLEM_NAMES
        is_trimul = (str(cfg.problem).lower() in GPU_PROBLEM_NAMES
                     and str(getattr(cfg, "problem_type", "trimul")).lower() == "trimul")
        if is_trimul and not os.environ.get("TTT_SUPERVISOR_EVAL_FILE"):
            script = Path(__file__).resolve()
            supervisor = script.parent / "runtime" / "run_supervisor.py"
            os.execv(sys.executable, [sys.executable, str(supervisor), "--",
                                      sys.executable, str(script), *sys.argv[1:]])
        # This must precede every import path that can initialize CUDA. Worker
        # and evaluation children set their own physical groups before import.
        _pin_training_process(cfg.training_gpu_ids)
        if cfg.evaluation_gpu_id is not None:
            os.environ["TTT_EVALUATION_GPU_ID"] = str(cfg.evaluation_gpu_id)

        # Save the reusable base configuration before runtime-only adjustments.
        from experiment_io import (append_step_result, make_experiment_dir,
                                   save_final_summary, save_step_summary)
        resume_dir = merged.pop("_resume_dir", None)
        saved_step_pool = None
        restart_step = 0
        checkpoint_available = False
        if resume_dir:
            bind_setting_log(Path(resume_dir) / "setting.log")
            # Read only the cursor via memory-mapped CPU storage before model
            # loading, so stale overflow recovery cannot consume a new batch.
            checkpoint = _load_training_checkpoint(resume_dir, mmap=True)
            if checkpoint is not None:
                checkpoint_available = True
                if cfg.reset != ("reference_reset" in checkpoint):
                    raise ValueError("KL reference reset mode differs between config.json and training_state.pt")
                restart_step = int(checkpoint["next_step"])
                adapter = Path(resume_dir) / checkpoint["adapter_dir"]
                if not adapter.is_dir():
                    raise FileNotFoundError(f"checkpoint adapter not found: {adapter}")
            else:
                try:
                    restart_step, _ = _legacy_resume_info(resume_dir)
                except FileNotFoundError:
                    restart_step = 0
            if local_replay and checkpoint is None:
                raise FileNotFoundError("Finishing a local step requires training_state.pt")
            del checkpoint
            if finish_pending_step:
                if restart_step >= cfg.num_steps:
                    raise ValueError("No pending training step remains")
                from evaluation.resume import SavedStepPool
                saved_step_pool = run_resources.enter_context(SavedStepPool(
                    resume_dir, restart_step, cfg, allow_pending=resume_pending_evaluations))
                if local_replay and cfg.problem in {"ac2", "ahc039", "ahc058"}:
                    merged.update(groups_per_step=cfg.groups_per_step, group_size=cfg.group_size)
            elif os.environ.get("TTT_SUPERVISOR_CONTINUE_STEP") != "1":
                from evaluation.resume import restart_from_checkpoint
                run_resources.enter_context(restart_from_checkpoint(
                    resume_dir, restart_step, local_only=cfg.evaluation_backend == "local"))
                # A manual resume starts the unfinished step again. Use a new
                # evaluation namespace so old stochastic candidates cannot be
                # mistaken for new requests with the same step/group indices.
                if (Path(resume_dir) / "shared_eval").exists():
                    from evaluation.shared_client import reset_shared_attempt
                    reset_shared_attempt(resume_dir, getattr(cfg, "shared_eval_socket", None))
        exp_dir = make_experiment_dir(cfg, resume_dir=resume_dir, config_dict=merged)
        shared_evaluator = None
        if cfg.evaluation_backend == "shared" and restart_step < cfg.num_steps:
            from evaluation.shared_client import SharedEvaluator
            shared_evaluator = SharedEvaluator(cfg, exp_dir)
            run_resources.callback(shared_evaluator.close)
        nibi_evaluator = None
        if (not finish_pending_step and cfg.evaluation_backend in ("nibi", "vulcan", "mixed")
                and restart_step < cfg.num_steps):
            if cfg.evaluation_backend == "mixed":
                from evaluation.routing import EvaluationRouter
                nibi_evaluator = EvaluationRouter(cfg, exp_dir)
            else:
                from evaluation.nibi import NibiEvaluator
                nibi_evaluator = NibiEvaluator(cfg, exp_dir)
            run_resources.callback(nibi_evaluator.close)
        for run_file_name in ("TTT_SUPERVISOR_RUN_FILE", "TTT_SUITE_RUN_FILE"):
            run_file_value = os.environ.get(run_file_name)
            if not run_file_value:
                continue
            run_file = Path(run_file_value)
            run_file_tmp = run_file.with_suffix(".tmp")
            run_file_tmp.write_text(str(Path(exp_dir).resolve()), encoding="utf-8")
            run_file_tmp.replace(run_file)
        setting_log_path = Path(exp_dir).resolve() / "setting.log"
        startup_log.bind(setting_log_path)
        if not resume_dir:
            bind_setting_log(setting_log_path)
    # Keep the full resolved settings in the file; show their grouped dashboard
    # once below. Restore normal print before loading/training begins.
    print = startup_log.print
    terminal_log_path = str(Path(exp_dir).resolve() / "temirnal.log")
    terminal_log.bind(terminal_log_path)
    if is_trimul and resume_dir and restart_step < cfg.num_steps:
        from runtime.run_supervisor import request_evaluation
        try:
            trimul_evaluation.completed_batch(exp_dir, restart_step, config=merged)
        except trimul_evaluation.EvaluationHandoff as handoff:
            request_evaluation(handoff.path)
            return
    if cfg.generation_backend == "vllm":
        from runtime.host_memory import validate_memory_handoff_runtime
        runtime = validate_memory_handoff_runtime(__file__)
        with (Path(exp_dir) / "runtime.json").open("w", encoding="utf-8") as handle:
            json.dump(runtime, handle, indent=2)
        runtime_message = (f"[runtime] checkout={runtime['checkout']}; memory handoff: {runtime['memory_handoff']}")
        setting_log_only(runtime_message, flush=True)
    print(f"[logs] terminal output: {terminal_log_path}", flush=True)
    result_log_path = Path(exp_dir).resolve() / "result.txt"
    result_log_path.touch(exist_ok=True)
    print(f"[logs] step results: {result_log_path}", flush=True)
    vllm_log_path = None
    dependency_log_path = None
    if cfg.generation_backend == "vllm":
        vllm_log_path = str((Path(exp_dir).resolve() / "vllm.log"))
        with open(vllm_log_path, "a", encoding="utf-8") as log_handle:
            log_handle.write(f'\n=== TTT vLLM log parent_pid={os.getpid()} run_dir={Path(exp_dir).resolve()} ===\n')
        print(f"[logs] vLLM output: {vllm_log_path}", flush=True)
        dependency_log_path = vllm_log_path
    else:
        dependency_log_path = str(Path(exp_dir).resolve() / "dependency_warnings.log")
        with open(dependency_log_path, "a", encoding="utf-8") as log_handle:
            log_handle.write(
                f"\n=== TTT dependency warnings parent_pid={os.getpid()} "
                f"run_dir={Path(exp_dir).resolve()} ===\n")
        print(f"[logs] dependency warnings: {dependency_log_path}", flush=True)

    # One effective seed for every generation stream. None => not seeded, which
    # is the original behaviour. Set once here and threaded through unchanged.
    run_seed = cfg.seed if cfg.deterministic else None
    print(f"[init] deterministic = {cfg.deterministic}" + (f" (seed {cfg.seed})" if cfg.deterministic else ""))

    cfg._h100_stream_experts = (
        cfg.hardware_profile == "H100" and not cfg.no_train
        and cfg.num_training_gpus == 2 and cfg.backend == "unsloth"
        and cfg.generation_backend == "vllm"
        and getattr(cfg, "gpt_oss_shared_lora", False)
        and cfg.coder_model_profile == "gpt-oss-120b")
    if not cfg.no_train:
        cfg.training_replica_device = 0

    # Build the problem from the merged config (the registry reads problem-only
    # knobs like num_circles / problem_type / budget_s / score_scale from here).
    from problems.registry import get_problem
    problem_config = dict(merged)
    problem_config.pop("eval_memory_mb", None)
    if cfg.os_scheduled_cpu_evaluation:
        problem_config = {**problem_config, "os_scheduled_cpu_evaluation": True}
    problem = get_problem(cfg.problem, problem_config)
    if cfg.problem in {"ahc039", "ahc058"} and not local_replay:
        from evaluation.ahc import check_environment, record_identity
        identity = (shared_evaluator.health["ahc_identity"] if shared_evaluator is not None
                    and shared_evaluator.mode == "weighted" else
                    check_environment(merged["eval_python"], cfg.problem))
        record_identity(exp_dir, identity)
        print(f"[evaluation] {cfg.problem} Python: {identity['python']}; verified 150 inputs")
    if ((not local_replay or resume_pending_evaluations) and cfg.problem in {"denoising", "optical_fiber"} and cfg.evaluation["local"]
            and merged.get("eval_python")):
        from evaluation.python_environment import check_evaluation_environment
        identity = check_evaluation_environment(cfg.problem, merged["eval_python"])
        print(f"[evaluation] {cfg.problem} Python: {identity['python']} (prefix: {identity['prefix']})")
    elif cfg.problem == "optical_fiber" and cfg.evaluation["local"]:
        from evaluation.optical_fiber import require_environment
        require_environment()
    denoising_report_cpus = ()
    if cfg.problem == "denoising" and not local_replay:
        from runtime.denoising_reporting import ensure_report_data, reporting_cpu_ids
        if cfg.os_scheduled_cpu_evaluation:
            raise ValueError("Denoising background reporting needs isolated local CPU evaluation")
        denoising_report_cpus = reporting_cpu_ids(cfg)
        ensure_report_data(cfg)
        print(f"[denoising-report] using evaluation CPUs {list(denoising_report_cpus)}")
    if nibi_evaluator is not None:
        problem._nibi_evaluator = nibi_evaluator
    if shared_evaluator is not None:
        problem._shared_evaluator = shared_evaluator
    if saved_step_pool is not None:
        problem._saved_step_pool = saved_step_pool
    if getattr(problem, "problem_type", "") == "trimul":
        from problems.gpu_mode import verify_benchmark_environment
        for gpu_id in problem.kernel_gpu_ids:
            verify_benchmark_environment(
                problem.kernel_python, problem.gpu_type, problem.triton_version,
                gpu_id=gpu_id)

    # Dataset-specific seed metrics also resolve the automatic baseline target.
    # Replay uses the checkpoint archive and the saved prompts. Computing fresh
    # Tabula seeds here would unnecessarily run the MAGIC evaluator.
    restored_shared_archive = (cfg.evaluation_backend == "shared" and
                              (checkpoint_available or (resume_dir and restart_step >= cfg.num_steps)))
    seeds = [] if local_replay or restored_shared_archive else None
    if cfg.problem == "denoising" and not local_replay:
        seeds = problem.seed_states()
    startup_log.begin_summary()
    print("=" * 70)
    print("Single-Model Discovery")
    print("=" * 70)
    problem_type = getattr(cfg, "problem_type", "")
    print(f"Problem:            {cfg.problem}" + (f" ({problem_type})" if problem_type else ""))
    if cfg.problem == "denoising":
        print(f"Dataset:            {problem.dataset}")
    print(f"Entrypoint:         {getattr(problem, 'entrypoint', '?')}")
    print(f"Metric:             {getattr(problem, 'metric_name', '?')} "
          f"({'maximize' if getattr(problem, 'maximize', True) else 'minimize'})")
    print(f"Coder model:        {cfg.coder_model_name}")
    print(f"Training backend:   {cfg.backend}")
    print(f"Generation backend: {cfg.generation_backend}")
    print(f"Hardware profile:   {cfg.hardware_profile}")
    print(f"Training GPUs:      physical {cfg.training_gpu_ids}")
    print("Training layout:    " + ("disabled (--no-train)" if cfg.no_train else "process-distributed LoRA"))
    if not cfg.no_train:
        print("Training scheduler: adaptive process-per-GPU")
    print(f"Generation GPUs:    {cfg.gpu_ids or 'in-process'}")
    evaluation_gpus = (cfg.gpu_ids if getattr(problem, "problem_type", "") == "trimul"
                       else cfg.evaluation_gpu_id)
    print(f"Evaluation GPU:     {evaluation_gpus if evaluation_gpus is not None else 'none'}")
    if local_replay:
        evaluation_mode = f"saved {cfg.problem} results; {saved_step_pool.pending_count} missing evaluations"
    elif cfg.evaluation_backend == "shared":
        if shared_evaluator is not None and shared_evaluator.mode == "weighted":
            evaluation_mode = (f"shared {shared_evaluator.cpu_count}-CPU budget; "
                               f"up to {shared_evaluator.capacity} {cfg.problem} candidates; "
                               f"{cfg.eval_cpus} CPUs per " + ("case" if cfg.problem in {"ahc039", "ahc058"} else "evaluation"))
        else:
            evaluation_mode = (f"shared FIFO, {shared_evaluator.capacity} total workers, "
                               f"{cfg.eval_cpus} CPUs per evaluation" if shared_evaluator is not None
                               else "shared FIFO; run already completed")
    elif cfg.evaluation_backend == "mixed":
        clusters = ", ".join(name.capitalize() for name in ("nibi", "vulcan") if cfg.evaluation[name])
        evaluation_mode = ("local CPU slots first; overflow to " if cfg.evaluation["local"] else "remote only: ") + clusters
    elif cfg.evaluation_backend in ("nibi", "vulcan"):
        evaluation_mode = f"{cfg.evaluation_backend.capitalize()} only; durable tasks across existing allocations"
    elif cfg.problem == "gpu_mode":
        evaluation_mode = "dedicated GPU benchmark evaluator"
    elif cfg.os_scheduled_cpu_evaluation:
        evaluation_mode = "Linux-scheduled, one sandbox per rollout on arrival"
    elif cfg.problem in {"ac1", "ac2", "erdos", "circle_packing", "denoising", "hadamard", "sums_diffs"}:
        unit = "CPU" if cfg.eval_cpus == 1 else "CPU pair"
        if cfg.problem == "hadamard":
            unit = f"group of {cfg.eval_cpus} CPUs"
        evaluation_mode = f"isolated, one sandbox per exclusive {unit}"
    else:
        evaluation_mode = f"isolated, {cfg.reward_workers} processes per logical CPU"
    print(f"CPU evaluation:    {evaluation_mode}")
    if cfg.generation_backend == "vllm":
        print(f"vLLM parallelism:   TP={cfg.vllm_tensor_parallel_size or 'auto'} "
              f"PP={cfg.vllm_pipeline_parallel_size}")
    print(f"Configured target:  {cfg.target}")
    target_label = "Print/baseline target" if cfg.problem == "denoising" else "Print/SOTA target"
    print(f"{target_label}:  {getattr(cfg, 'target_print', problem.target)}")
    print(f"Steps:              {cfg.num_steps}")
    selection = cfg.parent_selection
    selection_detail = f"c={cfg.puct_c}"
    print(f"Search selection:   {selection.upper()} ({selection_detail})")
    configured_advantage_mode = getattr(cfg, "advantage_mode", "entropic")
    hinge_mode = configured_advantage_mode in HINGE_MODES
    print(f"Groups per step:    {cfg.groups_per_step}")
    print(f"Group size:         {cfg.group_size}")
    print(f"Total rollouts/step: {cfg.groups_per_step * cfg.group_size}")
    print(f"LR:                 {cfg.learning_rate}")
    print(f"KL coef:            {cfg.kl_penalty_coef}")
    print(f"Advantage mode:     {getattr(cfg, 'advantage_mode', 'entropic')}")
    if cfg.reset and not cfg.no_train:
        print(f"Reference KL:       reset to learner when four-step gain < {cfg.reset_threshold:g}")
    print("Policy loss:        TTT token-summed importance sampling")
    print(f"Max new tokens:     {cfg.max_new_tokens}")
    if getattr(cfg, "coder_reasoning_effort", None) is not None:
        print(f"Coder reasoning:    {cfg.coder_reasoning_effort}")
    print(
        f"Coder sampling:     temperature={cfg.temperature}, "
        f"top_p={cfg.top_p}, "
        f"top_k={getattr(cfg, 'sampling_top_k', None)}, "
        f"min_p={getattr(cfg, 'sampling_min_p', None)}")
    print(f"Max seq length:     {cfg.max_seq_length}")
    if getattr(cfg, "coder_model_profile", "") in PACKED_GPT_OSS_PROFILES:
        fused_attention_label = ('GPT-OSS sink-aware Unsloth path (generic Flash-SDPA prohibited)')
    else:
        fused_attention_label = ("on" if cfg.fused_long_attention else "off")
    print(f"Fused long attention: {fused_attention_label}")
    print(f'LoRA:               rank={cfg.lora_rank}, alpha={cfg.lora_alpha}, dropout={cfg.lora_dropout}')
    print(f"Deterministic:      {cfg.deterministic}")
    if not cfg.no_train:
        print(f"Training memory cap: {100.0 * float(cfg.training_memory_fraction):g}% "
              "per GPU (96%->98%->99% staged exact long-rollout rescue)")
    print(f"Logprob chunk:      {cfg.logprob_chunk or 'off (single shot)'}")
    print(f"Seed:               {cfg.seed}")
    print(f"Sandbox timeout:    {cfg.sandbox_timeout_s}s")
    print("=" * 70)

    # ---- experiment dir ----
    startup_log.end_summary()
    action = "resuming in" if resume_dir else "writing all rollouts to"
    print(f"[init] {action}: {exp_dir}")

    # ---- seed states (problem-defined) ----
    if seeds is None:
        seeds = problem.seed_states()
    print(f"[init] problem produced {len(seeds)} seed state(s)")
    if cfg.problem == "optical_fiber":
        print("[optical] New runs start from the Fig. 1 DNANF construction; its score is unmeasured. "
              "Resumes restore their saved archive.")
    setting_log_only("Settings: setting.log   |   Terminal: temirnal.log   |   Results: result.txt")
    print = console_print
    if restart_step == 0:
        print_dashboard(startup_log.fields, exp_dir, resuming=bool(resume_dir))

    # ---- backend + model ----
    cfg._startup_step = restart_step
    parallel_trainer = None
    if not cfg.no_train:
        parallel_trainer = ProcessDistributedTrainer(
            cfg, exp_dir, dependency_log_path=dependency_log_path)
        trainer_startup.enter_context(parallel_trainer.loading_replicas())
    # Load backend FIRST so Unsloth can patch transformers if used.
    with startup_log.capture(loading=True), _route_dependency_notices(dependency_log_path):
        from models.model_backend import load_backend
        backend = load_backend(cfg.backend, cfg)
        model, tokenizer = backend.load()
    effective_4bit = bool(getattr(cfg, "effective_load_in_4bit", cfg.load_in_4bit))
    if getattr(cfg, "coder_model_profile", "") in PACKED_GPT_OSS_PROFILES:
        training_precision = "original packed MXFP4 (no NF4 re-quantization)"
    else:
        training_precision = ("BitsAndBytes 4-bit" if effective_4bit else "checkpoint/default precision")
    setting_log_only(f"[precision] training copy: {training_precision}")

    if cfg.generation_backend == "vllm":
        from runtime.gpu_runtime import validate_attention_heads
        validate_attention_heads(
            _attention_head_count(model), int(cfg.vllm_tensor_parallel_size), cfg.coder_model_name)

    import torch  # safe to import now
    import random
    random.seed(cfg.seed)
    if run_seed is not None:
        random.seed(run_seed)
        torch.manual_seed(run_seed)
        np.random.seed(run_seed)

    # Load policy weights before constructing the optimizer, so both describe
    # the same completed step.
    resume_payload = None
    legacy_resume = None
    start_step = 0
    hinge_frontier = None
    current_policy_adapter_path = None
    reference_reset = None
    if resume_dir:
        resume_payload = _load_training_checkpoint(exp_dir, mmap=True)
        if resume_payload is not None:
            start_step = int(resume_payload["next_step"])
            if cfg.reset:
                reference_reset = ReferenceResetState(**resume_payload["reference_reset"])
            if hinge_mode:
                if "hinge_frontier" not in resume_payload:
                    raise ValueError("hinge checkpoint is missing its pre-step frontier")
                hinge_frontier = resume_payload["hinge_frontier"]
            adapter_path = Path(exp_dir) / resume_payload["adapter_dir"]
            _load_adapter(model, adapter_path)
            current_policy_adapter_path = adapter_path
            setting_log_only(f"[resume] training checkpoint found; next step is {start_step}")
        else:
            if (hinge_mode or cfg.reset) and _adapter_exists(exp_dir):
                raise FileNotFoundError("Resuming this training mode requires its training_state.pt")
            initial_adapter = Path(exp_dir) / "adapter_initial"
            recreated_initial_adapter = False
            if hinge_mode or cfg.reset:
                if initial_adapter.is_dir():
                    _load_adapter(model, initial_adapter)
                    current_policy_adapter_path = initial_adapter
            else:
                legacy_resume = _legacy_resume_info(exp_dir)
                start_step, adapter_path = legacy_resume
                _load_adapter(model, adapter_path)
                current_policy_adapter_path = adapter_path
                print(
                    f"[resume] legacy run (no training_state.pt): restarting "
                    f"step {start_step} from {adapter_path.name}. The archive "
                    "will be reconstructed, but old PUCT/optimizer statistics "
                    "are unavailable."
                )

    optimizer_class = torch.optim.AdamW
    optimizer_options = {}
    if getattr(model, "_ttt_gpt_oss_shared_lora", False):
        from training.optimizer import HostMomentAdamW
        optimizer_class = HostMomentAdamW
        optimizer_options["hardware_profile"] = cfg.hardware_profile
    optimizer = optimizer_class(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
        betas=(cfg.adam_beta1, cfg.adam_beta2),
        eps=cfg.adam_epsilon,
        weight_decay=cfg.weight_decay,
        **optimizer_options,
    )
    if resume_payload is not None:
        optimizer.load_state_dict(resume_payload["optimizer"])
        setting_log_only("[resume] restored optimizer state")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    setting_log_only(f'[init] trainable params: {trainable:,} / total {total:,} ({100 * trainable / total:.2f}%)')

    # ---- sampler ----
    from search.sampler import make_sampler
    ac1_archive_seed = getattr(cfg, "ac1_archive_seed", None)
    ac1_ttt_rollouts = getattr(cfg, "ac1_ttt_rollouts", False)
    restored_selection = (resume_payload["sampler"].get("selection_mode", cfg.parent_selection)
                          if resume_payload is not None else cfg.parent_selection)
    if restored_selection != cfg.parent_selection:
        raise ValueError("saved sampler differs from the requested parent picker")
    refresh_seed = None
    if ac1_ttt_rollouts or ac1_archive_seed is not None:
        refresh_seed = problem.refresh_ac1_seed
    elif cfg.problem == "ac2":
        refresh_seed = problem.refresh_ac2_seed
    sampler = make_sampler(
        parent_selection=restored_selection,
        num_seeds=len(seeds) if seeds else cfg.num_seed_states,
        puct_c=cfg.puct_c,
        max_buffer_size=cfg.max_buffer_size,
        topk_children=cfg.topk_children_per_parent,
        seed_value=0.0,
        seed_states=seeds,
        ac1_archive_seed=ac1_archive_seed,
        refresh_seed=refresh_seed,
        ac1_ttt_rollouts=ac1_ttt_rollouts,
        seed_timestep=-1 if cfg.problem in UPSTREAM_ARCHIVE_PROBLEMS else 0,
        problem_name=cfg.problem,
        hadamard_diverse_parents=getattr(cfg, "hadamard_diverse_parents", 0),
    )
    if resume_payload is not None:
        sampler.load_state_dict(
            resume_payload["sampler"],
        )
        setting_log_only(f'[resume] restored exact {sampler.selection_mode.upper()} archive and search statistics')
    elif legacy_resume is not None:
        n_states, n_rollouts = _restore_legacy_archive(
            sampler, exp_dir, before_step=start_step, tokenizer=tokenizer)
        print(f'[resume] reconstructed {n_states} valid archived candidates from {n_rollouts} earlier rollouts')
    if resume_dir and getattr(problem, "name", "") == "gpu_mode":
        restored_observations = _restore_archive_observations(sampler, exp_dir)
        if restored_observations:
            print(f"[resume] restored evaluator output for "
                  f"{restored_observations} archived GPU candidate(s)")
    setting_log_only(f"[init] sampler archive size = {sampler.archive_size()}", flush=True)


    save_initial_seeds = cfg.problem in {"erdos", "ac2", "sums_diffs"} and start_step == 0
    if resume_payload is None and (is_trimul or hinge_mode or save_initial_seeds or cfg.reset):
        if current_policy_adapter_path is None:
            current_policy_adapter_path = Path(_save_adapter(
                model, exp_dir, start_step, directory_name="adapter_initial",
                base_policy=True))
        if cfg.reset:
            reference_reset = ReferenceResetState()
        _save_training_checkpoint(exp_dir, start_step, current_policy_adapter_path, sampler, optimizer,
                                  hinge_frontier=hinge_frontier, reference_reset=reference_reset)

    del resume_payload
    from runtime.host_memory import reclaim_unused_host_memory
    reclaim_unused_host_memory(torch, force=True)

    removed_adapters = _prune_adapter_snapshots(
        exp_dir,
        _live_adapter_snapshots(exp_dir, current_policy_adapter_path, reference_reset),
    )
    if removed_adapters:
        setting_log_only(f"[checkpoint] removed {len(removed_adapters)} superseded "
                         "adapter snapshot(s) while restoring the rolling checkpoint", flush=True)

    if parallel_trainer is not None:
        parallel_trainer.finish_startup(backend, model, tokenizer, optimizer)
    trainer_startup.close()

    # ---- generation pool ----
    gen_pool = None
    # vLLM forms exact TP/PP engines over every rollout card. Because those
    # cards also hold either training replicas or model shards, the two runtimes
    # alternate residency.
    use_gen_pool = bool(cfg.num_gpus) and (
        cfg.generation_backend == "vllm"
        or (cfg.num_gpus > 1 and cfg.num_training_gpus == 1))
    if use_gen_pool:
        from generation.gen_workers import (GenerationPool, HybridHFGenerationPool,
                                 PhasedVLLMGenerationPool, rollout_engine_options, worker_seed)
        gpu_ids = _parse_gpu_ids(cfg.gpu_ids)
        pool_options = dict(
            **rollout_engine_options(cfg),
            model_name=cfg.coder_model_name,
            num_workers=cfg.num_gpus,
            gpu_ids=gpu_ids,
            max_seq_length=cfg.max_seq_length,
            load_in_4bit=effective_4bit,
            seed=run_seed,
            gen_micro_batch=cfg.gen_micro_batch,
            backend=cfg.generation_backend,
            lora_rank=(cfg.lora_rank),
            vllm_tensor_parallel_size=cfg.vllm_tensor_parallel_size,
            vllm_pipeline_parallel_size=cfg.vllm_pipeline_parallel_size,
            vllm_sleep_level=cfg.vllm_sleep_level,
            # A sleeping GPT-OSS EngineCore retains enough CUDA/NCCL state to
            # starve the packed-MXFP4 trainer's fused dequant workspace.  A
            # fresh rollout pool is faster overall than training every step
            # through the OOM-driven unfused fallback.
            # Shared benchmark GPUs must be released by generation.
            vllm_persistent_workers=(0 if cfg.evaluation_shares_generation
                                     else _coder_vllm_persistent_workers(cfg)),
            # Training modes consume exact chosen-token prompt logprobs after
            # generation. Give that vocabulary projection explicit memory
            # headroom; this changes scheduling only, never the scores.
            vllm_token_scoring=not bool(cfg.no_train),
            vllm_staged_loading=cfg.vllm_staged_loading,
            vllm_log_path=vllm_log_path,
        )
        shared_lora = getattr(model, "_ttt_gpt_oss_shared_lora", False)
        unsharded_20b = (
            cfg.hardware_profile == "B200_full_ram" and cfg.generation_backend == "vllm"
            and getattr(cfg, "coder_model_profile", None) == "gpt-oss-20b"
            and cfg.vllm_tensor_parallel_size == cfg.vllm_pipeline_parallel_size == 1)
        if shared_lora or unsharded_20b:
            from generation.gen_workers import gpt_oss_coder_engine_options
            capture_rollouts = cfg.groups_per_step * cfg.group_size
            if cfg.hardware_profile in HOPPER_GPU_MEMORY_GIB and cfg.gen_micro_batch > 0:
                capture_rollouts = min(capture_rollouts, cfg.gen_micro_batch)
            pool_options["vllm_engine_options"] = gpt_oss_coder_engine_options(
                capture_rollouts,
                use_cuda_graphs=uses_throughput_profile(cfg.hardware_profile),
                shared_lora=shared_lora,
                rollout_workers=(cfg.num_gpus if unsharded_20b else 0),
                micro_batch=cfg.gen_micro_batch,
            )
        if cfg.generation_backend == "vllm":
            from runtime.host_memory import HostMemoryAdmission
            import multiprocessing
            pool_options["host_memory_admission"] = (
                getattr(parallel_trainer, "host_memory_admission", None)
                or HostMemoryAdmission(multiprocessing.get_context("spawn"), hardware_profile=cfg.hardware_profile))
            trainer_offloaded = False

            def _offload_trainer_for_generation():
                nonlocal trainer_offloaded
                disk_directory = getattr(cfg, "trainer_offload_dir", None)
                frozen_to_disk = bool(disk_directory)
                if (parallel_trainer is not None and parallel_trainer.is_offloaded):
                    return
                if parallel_trainer is None and trainer_offloaded:
                    return
                from runtime.host_memory import (
                    GIB, estimated_module_bytes, estimated_optimizer_bytes,
                    host_memory_info, reclaim_unused_host_memory, RAM_WAIT_TIMEOUT_S,
                )
                from runtime.incremental_offload import can_incrementally_offload, offload_optimizer
                incremental = can_incrementally_offload(model, cfg, disk_directory)

                # Reclaim cached activation-offload blocks on *every* trainer
                # process before allocating complete CPU model replicas. This
                # is a phase-boundary operation: it leaves live tensors and
                # gradients untouched and runs only once per rollout step.
                if parallel_trainer is not None:
                    cleanups = parallel_trainer.reclaim_host_memory()
                    required_bytes = parallel_trainer.estimated_host_offload_bytes(
                        frozen_to_disk=frozen_to_disk)
                else:
                    torch.cuda.synchronize()
                    cleanups = [reclaim_unused_host_memory(
                        torch,
                        cuda_devices=tuple(range(torch.cuda.device_count())),
                        force=True,
                    )]
                    required_bytes = int(
                        1.05 * (estimated_module_bytes(model, frozen_to_disk=frozen_to_disk)
                                + estimated_optimizer_bytes(optimizer))
                        + GIB
                    )

                reclaimed_bytes = sum(max(
                    0,
                    int(cleanup.get("pinned_cached_before", 0))
                    - int(cleanup.get("pinned_cached_after", 0)),
                ) for cleanup in cleanups)
                memory = host_memory_info()
                if reclaimed_bytes >= GIB:
                    available = ("unknown" if memory is None else f"{memory['available'] / GIB:.1f} GiB")
                    setting_log_only(
                        f"[host-memory] released "
                        f"{reclaimed_bytes / GIB:.1f} GiB of inactive pinned "
                        f"trainer cache; available RAM={available}",
                        flush=True,
                    )

                # Under host pressure, discard the sleeping coder backup so
                # the trainer can park safely. The coder reloads on next use.
                reserve_bytes = None
                if memory is not None:
                    if frozen_to_disk or uses_throughput_profile(cfg.hardware_profile):
                        from runtime.host_memory import host_memory_reserve_bytes
                        reserve_bytes = host_memory_reserve_bytes(memory, cfg.hardware_profile)
                    else:
                        reserve_bytes = 5 * GIB
                    target_available = required_bytes + reserve_bytes
                    discard = getattr(gen_pool, "discard_sleeping_host_residency", None)
                    if memory["available"] < target_available and callable(discard) and discard():
                        memory = host_memory_info() or memory
                        print(
                            "[host-memory] low-RAM guard discarded the sleeping "
                            "coder vLLM weight backup; it will reload on its next use",
                            flush=True,
                        )
                    # Incremental anonymous mappings remain resident after
                    # each chunk. If the complete replicas do not fit, do not
                    # begin a transfer that the host will later SIGKILL.
                    if (incremental and not disk_directory
                            and memory["available"] < target_available):
                        import shutil
                        automatic_disk_directory = (
                            Path(exp_dir) / ".trainer_offload"
                        )
                        disk_free = shutil.disk_usage(
                            automatic_disk_directory.parent).free
                        if disk_free >= required_bytes:
                            automatic_disk_directory.mkdir(
                                parents=True, exist_ok=True)
                            disk_directory = str(automatic_disk_directory)
                            frozen_to_disk = True
                            incremental = False
                            if parallel_trainer is not None:
                                required_bytes = (
                                    parallel_trainer.estimated_host_offload_bytes(
                                        frozen_to_disk=True)
                                )
                            else:
                                required_bytes = int(
                                    1.05 * (
                                        estimated_module_bytes(
                                            model, frozen_to_disk=True)
                                        + estimated_optimizer_bytes(optimizer)
                                    ) + GIB
                                )
                            print(
                                "[host-memory] complete trainer replicas do "
                                "not fit safely in RAM; streaming frozen "
                                "weights to the run-local offload directory "
                                "for this phase",
                                flush=True,
                            )
                        else:
                            # Full admission waits before allocating anything;
                            # it is slower than chunks but cannot overcommit.
                            incremental = False
                            print(
                                "[host-memory] insufficient RAM and disk for "
                                "safe trainer parking; waiting for the full "
                                "CPU allocation before starting the transfer",
                                flush=True,
                            )
                replica_label = (
                    "inactive training model"
                    if parallel_trainer is None
                    else f"all {parallel_trainer.world_size} trainer replicas"
                )
                destination = (f"disk ({disk_directory}); only adapters/optimizer stay in RAM"
                               if disk_directory else "CPU")
                setting_log_only(
                    f"[gpu] offloading {replica_label} to {destination} before "
                    "shared-GPU vLLM generation", flush=True)
                try:
                    host_admission = pool_options["host_memory_admission"]
                    transfer_options = ({"host_admission": host_admission,
                                         "deadline": time.monotonic() + RAM_WAIT_TIMEOUT_S}
                                        if incremental else {})
                    admission = (host_admission.prioritize_transfers() if incremental else host_admission.reservation(
                        required_bytes, stage="trainer CPU offload", priority=True,
                        reserve_bytes=reserve_bytes))
                    with admission:
                        if parallel_trainer is not None:
                            parallel_trainer.offload_for_generation(
                                purge_host_cache=False, disk_directory=disk_directory,
                                **transfer_options)
                        else:
                            if incremental:
                                offload_optimizer(optimizer, host_admission,
                                                  deadline=transfer_options["deadline"])
                            else:
                                _move_optimizer_state(optimizer, "cpu", hardware_profile=cfg.hardware_profile)
                            backend.offload_for_generation(disk_directory=disk_directory, **transfer_options)
                            import gc
                            gc.collect()
                            torch.cuda.empty_cache()
                            torch.cuda.ipc_collect()
                    trainer_offloaded = True
                except Exception as exc:
                    try:
                        if parallel_trainer is not None:
                            parallel_trainer.restore_after_generation()
                        else:
                            backend.restore_after_generation()
                            _restore_optimizer_state_to_parameters(optimizer)
                    except Exception:
                        pass
                    if isinstance(exc, HostMemoryUnavailable):
                        pool_options["host_memory_admission"].stop_waiting()
                        raise
                    raise RuntimeError(
                        "the training model could not be offloaded for the "
                        "shared vLLM rollout phase; use generation_backend=hf "
                        "for live-model generation on this runtime") from exc
                if cfg._h100_stream_experts:
                    _require_h100_generation_memory(cfg, gpu_ids)

            def _restore_trainer_after_generation():
                nonlocal trainer_offloaded
                if parallel_trainer is None:
                    setting_log_only("[gpu] keeping the inactive model offloaded")
                elif parallel_trainer.is_offloaded:
                    setting_log_only("[gpu] keeping trainer replicas offloaded until the adapter update", flush=True)
                else:
                    trainer_offloaded = False

            gen_pool = PhasedVLLMGenerationPool(
                before_start=_offload_trainer_for_generation,
                after_stop=_restore_trainer_after_generation,
                **pool_options,
            )
            setting_log_only(
                f"[init] phase-shared vLLM pool configured across all "
                f"rollout GPUs {gpu_ids}", flush=True)
        else:
            # Do not load a duplicate base model beside the trainer. Rank zero
            # is the live HF/Unsloth training model; only the remaining cards
            # need worker processes.
            remote_options = dict(pool_options)
            remote_options["num_workers"] = len(gpu_ids) - 1
            remote_options["gpu_ids"] = gpu_ids[1:]
            remote_pool = GenerationPool(**remote_options)
            local_cap = {"value": 0}

            def _local_hf_rollouts(prompts_by_group, counts_by_group,
                                   adapter_path,
                                   max_new_tokens, temperature, top_p,
                                   step_idx, top_k=None, min_p=None, seed_epoch=0,
                                   context_short=False, phase1_context=None):
                backend.set_inference_mode()
                if run_seed is not None:
                    local_seed = (worker_seed(run_seed, step_idx, 0) + seed_epoch * 32_452_843) % (2**31 - 1)
                    torch.manual_seed(local_seed)
                    torch.cuda.manual_seed_all(local_seed)
                try:
                    adapter_context = (backend.disable_adapter() if adapter_path is None else nullcontext())
                    with adapter_context:
                        yield from generate_prompt_jobs(
                            model, tokenizer, prompts_by_group,
                            counts_by_group, cfg,
                            max_new_tokens=max_new_tokens,
                            temperature=temperature, top_p=top_p,
                            top_k=top_k, min_p=min_p,
                            cap_state=local_cap, context_short=context_short)
                finally:
                    backend.set_training_mode()

            gen_pool = HybridHFGenerationPool(remote_pool=remote_pool, local_iter=_local_hf_rollouts)
            print(f"[init] hybrid HF rollout pool: live trainer on "
                  f"physical GPU {gpu_ids[0]} plus persistent workers "
                  f"{gpu_ids[1:]}")
        if cfg.gen_micro_batch and cfg.gen_micro_batch > 0:
            limit_name = ("max_num_seqs" if cfg.generation_backend == "vllm" else "micro-batch")
            limit_scope = ("/engine" if cfg.generation_backend == "vllm" else "/GPU")
            setting_log_only(
                f"[init] generation pool ready "
                f"({limit_name} {cfg.gen_micro_batch}{limit_scope})",
                flush=True)
        else:
            setting_log_only("[init] generation pool ready", flush=True)
    else:
        if cfg.num_training_gpus > 1:
            print(f"[init] model-parallel HF generation across training GPUs "
                  f"{cfg.training_gpu_ids}; prompts remain cross-batched")
        else:
            print("[init] single-GPU generation (no worker pool)")

    # ---- main loop ----
    from experiment_io import StepPlotter
    step_plotter = StepPlotter(exp_dir, cfg.problem)
    denoising_reporter = None
    evaluation_complete = step_plotter.submit
    # A finish-pending launch immediately restarts; the next launch replays its snapshots.
    if cfg.problem == "denoising" and not finish_pending_step:
        from runtime.denoising_reporting import DenoisingReporter
        denoising_reporter = DenoisingReporter(exp_dir, cfg, denoising_report_cpus)
        def evaluation_complete(step):
            denoising_reporter.submit(step)
            step_plotter.submit(step)
    cumulative_training_seconds = 0.0
    for completed_step in range(start_step):
        summary_path = (Path(exp_dir) / f"step{completed_step:02d}" / f"step{completed_step:02d}.summary.json")
        try:
            completed_summary = json.loads(summary_path.read_text())
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        if "result_metric_name" in completed_summary:
            ahc = cfg.problem in {"ahc039", "ahc058"}
            if ahc:
                from evaluation.ahc_reporting import step_totals
                totals = step_totals(completed_summary)
                if any(completed_summary.get(key) != value for key, value in totals.items()):
                    completed_summary.update(totals)
                    save_step_summary(exp_dir, completed_step, completed_summary)
            append_step_result(exp_dir, completed_step, completed_summary, replace_existing=ahc)
        cumulative_training_seconds += float(completed_summary.get("training_seconds", 0.0) or 0.0)
    if cumulative_training_seconds:
        print(f'[resume] prior cumulative training time: {cumulative_training_seconds:.1f}s')
    if start_step > 0 and cfg.problem in {"ahc039", "ahc058"}:
        step_plotter.submit(start_step - 1)
    generation_restart_reason = None
    evaluation_handoff = None
    active_step = None
    nibi_ttt_rollouts = (
        cfg.hardware_profile == "H100" and bool(os.environ.get("TTT_NIBI_VLLM_CACHE"))
        and cfg.problem == "ac1" and cfg.generation_backend == "vllm"
        and getattr(gen_pool, "_shared_gpt_oss", False))
    try:
        if start_step >= cfg.num_steps:
            print(f"[resume] run already reached requested num_steps={cfg.num_steps}")
        stop_step = min(cfg.num_steps, start_step + 1) if finish_pending_step else cfg.num_steps
        for step in range(start_step, stop_step):
            active_step = int(step)
            step_cfg = cfg
            setting_log_only(
                f"[step {step}] batch: G={cfg.groups_per_step} K={cfg.group_size} "
                f"({cfg.groups_per_step * cfg.group_size} coder rollouts)", flush=True)

            pending_artifacts = None

            if saved_step_pool is None and cfg.evaluation_backend in ("nibi", "vulcan", "mixed", "shared"):
                from evaluation.nibi import partial_rollouts
                pending_artifacts = partial_rollouts(exp_dir, step, cfg)
            # A newly initialized GPT-OSS LoRA has zero output. Resumed
            # and updated policies must use their actual saved adapter.
            sample_base_policy = nibi_ttt_rollouts and not resume_dir and step == 0
            # Use immutable learner snapshots when an adapter can also be
            # revisited for KL scoring. vLLM caches LoRA weights by path.
            use_checkpoint = nibi_ttt_rollouts or (reference_reset is not None and not cfg.no_train)
            sampling_adapter = current_policy_adapter_path if use_checkpoint else None
            stats = train_step(
                backend, model, tokenizer, sampler, optimizer, step, step_cfg,
                exp_dir, problem, gen_pool, parallel_trainer=parallel_trainer,
                sampling_adapter_path=sampling_adapter,
                reference_reset=reference_reset,
                sample_base_policy=sample_base_policy,
                evaluation_complete=evaluation_complete,
                pending_artifacts=pending_artifacts, hinge_frontier=hinge_frontier)

            stats = stats or {}
            step_training_seconds = float(stats.get("training_seconds", 0.0) or 0.0)
            cumulative_training_seconds += step_training_seconds
            stats["training_seconds"] = step_training_seconds
            stats["cumulative_training_seconds"] = cumulative_training_seconds
            print(f"[step {step}] TOTAL TRAINING TIME: "
                  f"{step_training_seconds:.1f}s  "
                  f"(run cumulative {cumulative_training_seconds:.1f}s)",
                  flush=True)

            # Version the adapter first, then atomically advance the state
            # pointer. A crash during either write leaves the previous pair
            # valid.
            adapter_path = _save_adapter(model, exp_dir, step)
            next_frontier = stats["hinge_frontier_after"] if hinge_mode else None
            if reference_reset is not None and not cfg.no_train:
                previous_adapter = reference_reset.adapter_dir
                reference_reset, gain = reference_reset.after_update(
                    stats, Path(adapter_path).name, cfg.reset_threshold)
                promoted = reference_reset.adapter_dir != previous_adapter
                stats.update(next_reference_adapter=reference_reset.adapter_dir or "base",
                             reset_gain=gain, reset_triggered=promoted)
                if promoted:
                    print(f"[step {step}] KL reference reset to {reference_reset.adapter_dir} for step {step + 1} "
                          f"(four-step gain {gain:.6g} < {cfg.reset_threshold:g})", flush=True)
            checkpoint_path = _save_training_checkpoint(exp_dir, step + 1, adapter_path, sampler, optimizer,
                                                        hinge_frontier=next_frontier, reference_reset=reference_reset)
            hinge_frontier = next_frontier
            step_summary = {
                "step": step,
                "completed": True,
                "next_step": step + 1,
                "adapter_dir": Path(adapter_path).name,
                "checkpoint": Path(checkpoint_path).name,
                "archive_size": sampler.archive_size(),
                "groups_per_step": int(cfg.groups_per_step),
                "group_size": int(cfg.group_size),
                **(stats or {}),
            }
            if cfg.problem == "circle_packing":
                best = (sampler.best_raw_state(maximize=bool(problem.maximize)) or sampler.best_state())
                if best is not None and best.construction:
                    from experiment_io import _atomic_write_bytes, _atomic_write_text

                    step_dir = Path(exp_dir) / f"step{step:02d}"
                    step_dir.mkdir(exist_ok=True)
                    problem.export_solution(step_dir, best)
                    _atomic_write_text(step_dir / "best_code.py", best.code or "")
                    for name in ("best_code.py", "best_score.txt", "best_packing.json", "best_packing.csv"):
                        _atomic_write_bytes(Path(exp_dir) / name, (step_dir / name).read_bytes())
            if cfg.problem in {"hadamard", "sums_diffs"}:
                best = sampler.best_raw_state(maximize=True) or sampler.best_state()
                if best is not None and best.construction:
                    problem.export_solution(Path(exp_dir) / f"step{step:02d}", best)
                    problem.export_solution(exp_dir, best)
            save_step_summary(exp_dir, step, step_summary)
            step_plotter.submit_advantages(step)
            if is_trimul:
                batch_path = trimul_evaluation.batch_path(exp_dir, step)
                batch_path.unlink(missing_ok=True)
            if is_trimul or False:
                for sidecar in (Path(exp_dir) / f"step{step:02d}").glob("*.reference_logprobs.zlib"):
                    sidecar.unlink(missing_ok=True)
            append_step_result(exp_dir, step, step_summary)
            current_policy_adapter_path = Path(adapter_path)
            live_adapters = _live_adapter_snapshots(exp_dir, current_policy_adapter_path, reference_reset)
            removed_adapters = _prune_adapter_snapshots(exp_dir, live_adapters)
            if removed_adapters:
                retained = ", ".join(path.name for path in live_adapters)
                setting_log_only(f"[checkpoint] removed {len(removed_adapters)} "
                                 f"superseded adapter snapshot(s); retained {retained}", flush=True)
            print(f"[checkpoint] completed step {step}; resume at step {step + 1}")
    except trimul_evaluation.EvaluationHandoff as handoff:
        evaluation_handoff = handoff.path
        setting_log_only(f"[step {active_step}] saved TriMul candidates; shutting down all model processes", flush=True)
    except _H100GenerationHandoffMemoryError as error:
        # The first step in a fresh process has already received a clean CUDA
        # context. Retry only after this process has published a newer checkpoint.
        if active_step is None or active_step <= start_step:
            raise
        generation_restart_reason = (
            f"{error} Releasing trainer CUDA contexts and resuming at step {active_step}")
    finally:
        # Plotting uses no GPUs and never delays generation of the next step.
        # Finish queued figures on normal completion; cancel pending work when
        # the training loop exits with an exception or interruption.
        step_plotter.close(wait=sys.exc_info()[0] is None and generation_restart_reason is None)
        if gen_pool is not None:
            setting_log_only("[shutdown] stopping generation pool ...")
            gen_pool.shutdown()
        if parallel_trainer is not None:
            print("[shutdown] stopping process-distributed trainer ...")
            parallel_trainer.shutdown(
                for_restart=(generation_restart_reason is not None))
        if denoising_reporter is not None:
            denoising_reporter.close(wait=sys.exc_info()[0] is None and generation_restart_reason is None)
        if cfg.problem in {"ahc039", "ahc058"} and problem._evaluator is not None:
            problem._evaluator.close()

    if evaluation_handoff is not None:
        from runtime.run_supervisor import request_evaluation
        request_evaluation(evaluation_handoff)
        return
    if generation_restart_reason is not None:
        print(f"[gpu] {generation_restart_reason}", flush=True)
        if os.environ.get("TTT_SUPERVISOR_RESTART_FILE"):
            from runtime.run_supervisor import request_restart
            request_restart(generation_restart_reason)
            return
        restart_training(exp_dir)

    if nibi_evaluator is not None:
        nibi_evaluator.finish()

    if finish_pending_step:
        print(f"[resume] pending step {start_step} checkpointed; automatically resuming step {start_step + 1}")
        if os.environ.get("TTT_SUPERVISOR_RESTART_FILE"):
            from runtime.run_supervisor import NEXT_STEP_RESTART, request_restart
            request_restart(NEXT_STEP_RESTART)
            return
        restart_training(exp_dir, continue_step=False)

    # ---- summary ----
    print("\n" + "=" * 70)
    print("TRAINING DONE")
    print("=" * 70)
    # Use the problem-native best-ever record, not merely the best state that
    # survived archive deduplication/pruning.
    best = (sampler.best_raw_state(maximize=bool(problem.maximize)) or sampler.best_state())
    if best is not None:
        raw = f"  (raw {getattr(problem, 'metric_name', 'metric')} = {best.raw_score:.9f})" \
            if best.raw_score is not None else ""
        if problem.name in {"ahc039", "ahc058"}:
            from evaluation.ahc_reporting import format_score
            raw = f"  ({format_score(best.raw_score)})"
        print(f"Best reward (higher=better): {best.value:.9f}{raw}")
        print(f"Found at step:     {best.timestep}")
        best_code = best.code
        if ac1_ttt_rollouts or cfg.problem == "denoising":
            best_code = ttt_ac1_program(best_code) or best_code
        print(f"\n--- best code ---\n{best_code}\n--- end ---")
        optical_final = None
        if problem.name == "optical_fiber":
            from analysis.optical_metrics import optical_state_metrics
            optical_final = optical_state_metrics(best)
        save_final_summary(exp_dir, best.value, best_code, best.timestep,
                           best_construction=(_as_float_list(
                               getattr(best, "construction", None),
                               cfg.max_saved_construction)
                               if getattr(problem, "saves_construction", False)
                               else None),
                           best_raw_score=(float(best.raw_score) if best.raw_score is not None else None),
                           trimul_reporting=(
                               trimul_reporting.state_report(exp_dir, best)
                               if is_trimul else None), optical_metrics=optical_final,
                           source_extension=problem.source_extension)
    else:
        print("No valid solution was ever produced.")
        save_final_summary(exp_dir, None, None, None)
    if cfg.problem == "circle_packing" and best is not None and best.construction:
        problem.export_solution(exp_dir, best)
    if cfg.problem in {"hadamard", "sums_diffs"} and best is not None and best.construction:
        problem.export_solution(exp_dir, best)
    print(f"\nAll outputs saved under: {exp_dir}")


if __name__ == "__main__":
    try:
        main()
    except HostMemoryTimeout as error:
        print(f"[stop] {error}\n[resume] Saved checkpoints and rollout artifacts are retained. "
              "Restart with --resume and the run directory printed above.", flush=True)
        raise SystemExit(75) from None
