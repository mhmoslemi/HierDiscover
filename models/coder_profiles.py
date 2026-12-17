"""Coder model defaults for prompts and placement."""

import json
from pathlib import Path

PACKED_GPT_OSS_PROFILES = frozenset({"gpt-oss-20b", "gpt-oss-120b"})


def _profile_default(merged, key, value, explicit_keys):
    """Apply an automatic model default unless configuration set the key."""
    if key not in explicit_keys:
        merged[key] = value


def _model_basename(model_name):
    normalized = str(model_name or "").strip().rstrip("/").replace("\\", "/")
    return normalized.rsplit("/", 1)[-1].lower()


def _coder_model_profile(model_name):
    """Return the automatic runtime contract for explicitly supported coders."""
    basename = _model_basename(model_name)
    if basename in PACKED_GPT_OSS_PROFILES:
        return {
            "name": basename,
            "native_context": 131_072,
            "max_output": 131_072,
            "reasoning_effort": "high",
            # Modern Unsloth trains the published MXFP4 experts while keeping
            # them packed. This is the same base used by vLLM, without NF4
            # re-quantization or a second full-precision model copy.
            "training_4bit": False,
            "training_memory_fraction": 0.88,
            "vllm_runtime_reserve_gib": 5.0,
        }
    return None


def _coder_vllm_persistent_workers(cfg):
    """Release coder engines when requested, or for GPT-OSS adapter training."""
    if bool(getattr(cfg, "reload_coder_between_phases", False)):
        return 0
    if (getattr(cfg, "coder_model_profile", "") in PACKED_GPT_OSS_PROFILES
            and not bool(getattr(cfg, "no_train", False))):
        return 0
    return None


def _resolve_coder_token_limits(merged):
    """Resolve coder limits, enforcing TTT's limits when short context is enabled.

    Known coder profiles run first. Other checkpoints supply their context
    through config.json; reading that small file does not load any weights or
    initialize CUDA. No RoPE scaling or context extension is enabled here.
    """
    # Recomputed on every launch; only tasks with their own TTT budget carry it.
    merged.pop("phase1_context", None)
    if merged.get("context_short", False):
        from generation.short_context import CONTEXT_WINDOW, PHASE1_CONTEXT, PHASE1_CONTEXT_BY_PROBLEM
        merged["max_seq_length"] = merged["max_new_tokens"] = CONTEXT_WINDOW
        limit = PHASE1_CONTEXT_BY_PROBLEM.get(merged.get("problem"))
        if limit is not None:
            merged["phase1_context"] = limit
        print(f"[config] context_short: 32768 context; {limit or PHASE1_CONTEXT} prompt + thinking; "
              "forced final continuation with a 50-token reserve")
        return
    keys = ("max_seq_length", "max_new_tokens")
    if all(key in merged for key in keys):
        return
    if "max_seq_length" not in merged:
        model_name = merged["coder_model_name"]
        try:
            model_path = Path(model_name).expanduser()
            if model_path.is_dir():
                config_path = model_path / "config.json"
            else:
                from huggingface_hub import hf_hub_download
                config_path = Path(hf_hub_download(model_name, "config.json"))
            metadata = json.loads(config_path.read_text())
            context = None
            for candidate in (metadata.get("text_config"), metadata):
                if not isinstance(candidate, dict):
                    continue
                for key in ("max_position_embeddings", "n_positions", "max_seq_len"):
                    value = candidate.get(key)
                    if (isinstance(value, int) and not isinstance(value, bool) and value > 0):
                        context = value
                        break
                if context is not None:
                    break
            if context is None:
                raise ValueError("checkpoint config has no positive context length")
        except Exception as exc:
            raise ValueError(
                f"Cannot resolve the coder context limit for {model_name!r}; "
                "make its config.json available or explicitly set max_seq_length. "
                f"Details: {exc}") from exc
        merged["max_seq_length"] = context
    # With no separate output cap, allow all context remaining after the prompt.
    merged.setdefault("max_new_tokens", int(merged["max_seq_length"]))
    print(f"[config] coder token limits: max_seq={merged['max_seq_length']}, "
          f"max_new={merged['max_new_tokens']}; output is capped by the "
          "remaining context after the prompt")


def _apply_coder_model_profile(merged, explicit_keys=frozenset()):
    """Wire reasoning, context, rollout, and exact-training behavior by model.

    Explicit YAML, saved configuration, and CLI values override the defaults.
    """
    profile = _coder_model_profile(merged["coder_model_name"])
    if profile is None:
        merged.pop("coder_model_profile", None)
        return

    native_context = int(profile["native_context"])
    merged["coder_model_profile"] = str(profile["name"])
    _profile_default(merged, "coder_reasoning_effort", str(profile["reasoning_effort"]), explicit_keys)
    _profile_default(merged, "max_seq_length", native_context, explicit_keys)
    _profile_default(merged, "max_new_tokens", int(profile["max_output"]), explicit_keys)

    # Quantization and placement describe only the differentiable copy. The
    # aligned GPT-OSS profile keeps the original checkpoint name on both sides.
    _profile_default(merged, "load_in_4bit", bool(profile["training_4bit"]), explicit_keys)
    _profile_default(
        merged, "training_memory_fraction",
        float(profile.get("training_memory_fraction", 0.80)), explicit_keys)

    # The model profile leaves memory outside vLLM's KV cache for CUDA/NCCL
    # and the bounded exact-token projection. The layout planner also accounts
    # for startup weight conversion before choosing the smallest fitting TP
    # group.
    _profile_default(merged, "vllm_gpu_memory_utilization", 0.965, explicit_keys)
    _profile_default(merged, "vllm_quantization", "", explicit_keys)
    _profile_default(merged, "gen_micro_batch", "auto", explicit_keys)
    _profile_default(merged, "vllm_max_num_batched_tokens", "auto", explicit_keys)
    merged["vllm_runtime_reserve_override_gib"] = float(profile["vllm_runtime_reserve_gib"])
    _profile_default(merged, "vllm_staged_loading", True, explicit_keys)
    # Exact long-context training policy. This does not shorten, approximate,
    # or discard a trajectory. It selects exact memory-saving execution modes
    # before known-failing ordinary attempts and raises if all exact modes are
    # exhausted.
    merged["strict_exact_long_training"] = True
    _profile_default(merged, "fused_long_attention", True, explicit_keys)
    merged["long_training_checkpoint_min_tokens"] = 16_384
    merged["long_training_headroom_min_tokens"] = 32_768
    # CPU activation traffic is much slower than recomputation. Use it only
    # after an actual OOM proves it necessary; the persistent OOM profile then
    # starts comparable later trajectories in that exact fallback directly.
    merged["long_training_cpu_offload_min_tokens"] = None

    print(
        f"[model-profile] {profile['name']}: context limit="
        f"{merged['max_seq_length']}, max generated tokens="
        f"{merged['max_new_tokens']}, reasoning="
        f"{merged['coder_reasoning_effort']}, rollout target=maximum memory-safe replicas; "
        "explicit YAML/config values take precedence; "
        "exact long-context training enabled",
        flush=True,
    )
