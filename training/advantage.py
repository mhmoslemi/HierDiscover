"""Adaptive-beta, leave-one-out entropic advantages for discovery training."""

import math
import numpy as np


ENTROPIC_KL_BUDGET = math.log(2)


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
