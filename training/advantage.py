"""Adaptive-beta, leave-one-out entropic advantages for discovery training.

SPO-RS uses its separate run-wide value tracker in spo_rs.py.
"""

import math
import numpy as np


ENTROPIC_KL_BUDGET = math.log(2)
INVARIANT_LOGIT_CAP = 10.0


def _bisect_kl(kl_at, budget, hi, iterations):
    lo = 0.0
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if kl_at(mid) < budget:
            lo = mid
        else:
            hi = mid
    return lo, hi


def nonconstant_reward_group_ids(rewards_by_group):
    """Match upstream's raw-reward filter, retaining the first group if all tie."""
    retained = {group_id for group_id, rewards in rewards_by_group.items()
                if any(reward != rewards[0] for reward in rewards[1:])}
    return retained or set(list(rewards_by_group)[:1])


def entropic_adaptive_advantages(
    rewards: np.ndarray,
    gamma: float = ENTROPIC_KL_BUDGET,
    beta_max: float = 1e6,
    n_bisect: int = 60,
    eps: float = 1e-12,
):
    """
    Compute leave-one-out entropic advantages for one group.

    rewards: shape (K,) — rewards of the K rollouts from the same parent.

    Returns:
      advantages: shape (K,) — what the policy gradient gets weighted by
      beta:       the temperature found by bisection

    Uses upstream's float32 Torch reductions, including beta's doubling cap.
    """
    import torch

    r = torch.as_tensor(rewards, dtype=torch.float32, device="cpu")
    K = r.shape[0]
    if K == 0:
        return r.numpy(), 0.0
    if K == 1:
        beta = r.new_tensor(0.0)
    else:
        logK = math.log(K)

        def kl_at(beta_scalar):
            logits = r.new_tensor(beta_scalar) * (r - r.max(dim=0, keepdim=True).values)
            logq = logits - torch.logsumexp(logits, dim=0, keepdim=True)
            q = torch.exp(logq)
            return float((q * (logq + logK)).sum(dim=0).mean().item())

        hi = 1.0
        if kl_at(hi) < gamma:
            while hi < beta_max and kl_at(hi) < gamma:
                hi *= 2.0
            beta = r.new_tensor(hi) if kl_at(hi) < gamma else None
        else:
            beta = None
        if beta is None:
            _, hi = _bisect_kl(kl_at, gamma, hi, n_bisect)
            beta = r.new_tensor(hi)

    e = torch.exp(beta * (r - r.max(dim=0, keepdim=True).values))
    Z_loo = e if K == 1 else (e.sum(dim=0, keepdim=True) - e) / (K - 1)
    w = e / (Z_loo + eps)
    advantages = w - 1.0
    return advantages.numpy(), float(beta.item())


def capped_weighted_tilt(scaled_rewards, probabilities):
    """Fit the tilt on centered, range-scaled rewards with a fixed logit cap."""
    def statistics(theta):
        logits = theta * scaled_rewards
        weights = probabilities * np.exp(logits)
        total = float(weights.sum())
        log_partition = math.log(total)
        kl = float(np.sum(weights * logits)) / total - log_partition
        return log_partition, max(0.0, kl)

    theta = INVARIANT_LOGIT_CAP
    log_partition, kl = statistics(theta)
    if kl > ENTROPIC_KL_BUDGET:
        theta, _ = _bisect_kl(lambda value: statistics(value)[1], ENTROPIC_KL_BUDGET, theta, 60)
        log_partition, kl = statistics(theta)
    return theta, log_partition, kl


def invariant_group_advantages(rewards):
    """Leave-one-out advantages using the uniform version of the capped tilt."""
    if rewards.size < 2:
        return np.zeros_like(rewards), 0.0, 0.0, 0.0
    center = float(rewards.max())
    span = center - float(rewards.min())
    if not math.isfinite(span):
        raise FloatingPointError("nonfinite invariant reward range")
    if span == 0.0:
        return np.zeros_like(rewards), 0.0, 0.0, 0.0
    scaled = (rewards - center) / span
    probabilities = np.full(rewards.size, 1.0 / rewards.size)
    theta, _, kl = capped_weighted_tilt(scaled, probabilities)
    logits = theta * scaled
    weights = np.exp(logits)
    sibling_mean = (weights.sum() - weights) / (rewards.size - 1)
    return np.expm1(logits - np.log(sibling_mean)), theta, span, kl


def decompose_advantages(log_rewards, group_size, log_history_mean):
    """Blend the sibling and historical baselines by their estimated errors."""
    rewards = np.exp(log_rewards).reshape(-1, group_size)
    group_count = rewards.shape[0]
    group_means = rewards.mean(axis=1)
    within = float(np.var(rewards, axis=1, ddof=1).mean())
    between = 0.0
    if group_count > 1:
        between = max(0.0, float(np.var(group_means, ddof=1)) - within / group_size)

    drift = 0.0
    if log_history_mean is None:
        history_mean = (rewards.sum() - rewards) / (rewards.size - 1)
    else:
        history_mean = math.exp(log_history_mean)
        drift = max(0.0, (float(group_means.mean()) - history_mean) ** 2
                    - between / group_count - within / rewards.size)

    historical_error = between + drift
    sibling_error = within / (group_size - 1)
    weight = historical_error / (historical_error + sibling_error) if historical_error else 0.0
    sibling_mean = (rewards.sum(axis=1, keepdims=True) - rewards) / (group_size - 1)
    baseline = weight * sibling_mean + (1.0 - weight) * history_mean
    sibling = np.expm1(log_rewards - np.log(sibling_mean.ravel()))
    applied = np.expm1(log_rewards - np.log(baseline.ravel()))
    return sibling, applied, weight
