"""Refine asymmetric blocks, flat-convolution prefixes and random shapes on finer FFT grids."""

import time
import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from scipy.optimize import Bounds, minimize

BUDGET_SECONDS = 1000.0
MAX_POINTS = 300_000


class SearchDeadline(Exception):
    pass


def normalize_heights(heights):
    h = np.maximum(np.asarray(heights, dtype=np.float64), 0.0)
    if h.ndim != 1 or not h.size or not np.isfinite(h).all() or h.max() <= 0:
        return np.ones(128, dtype=np.float64)
    return h / h.max()


def fast_score(h):
    n = len(h)
    spectrum = rfft(h, next_fast_len(2 * n - 1))
    conv = irfft(spectrum * spectrum, next_fast_len(2 * n - 1))[:2 * n - 1]
    return float(2 * n * conv.max() / np.sum(h) ** 2)


def minimax_objective(h, context):
    """Smooth maximum of normalized convolution, with its analytic gradient."""
    if time.monotonic() >= context["deadline"]:
        raise SearchDeadline
    mass = float(h.sum())
    if mass <= 1e-100:
        return 1e10, -np.ones_like(h)
    n = len(h)
    spectrum = rfft(h, context["nfft"])
    conv = irfft(spectrum * spectrum, context["nfft"])[:2 * n - 1]
    scale = 2.0 * n / mass ** 2
    ratios = scale * conv
    peak = float(ratios.max())
    if np.isfinite(peak) and peak < context["score"]:
        context["score"], context["best"] = peak, h.copy()
    temperature = context["temperature"]
    weights = np.exp((ratios - peak) / temperature)
    weight_sum = float(weights.sum())
    weights /= weight_sum
    loss = peak + temperature * np.log(weight_sum)
    correlation = irfft(rfft(weights, context["nfft"]) * spectrum.conj(),
                        context["nfft"])[:n]
    gradient = 2.0 * scale * correlation - 2.0 * np.dot(weights, ratios) / mass
    return float(loss), gradient


def polish(h, deadline, mode="coarse"):
    x = normalize_heights(h)
    x /= x.mean()
    context = {"deadline": deadline, "nfft": next_fast_len(2 * len(x) - 1),
               "best": x.copy(), "score": fast_score(x)}
    options = {"maxiter": 450, "ftol": 1e-15, "gtol": 1e-10, "maxls": 30}
    if mode == "lift":
        # Reheat after splitting cells, then resolve increasingly close peaks.
        temperatures = (0.003, 5e-4, 8e-5, 1e-5, 1e-6, 1e-7, 1e-8)
        options.update(maxiter=1500, gtol=1e-11)
    elif mode == "fine":
        temperatures = (1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9)
    else:
        temperatures = (0.02, 0.005, 0.001, 2e-4, 4e-5, 8e-6, 1e-6)
    try:
        for temperature in temperatures:
            context["temperature"] = temperature
            result = minimize(minimax_objective, x, args=(context,), jac=True,
                              method="L-BFGS-B", bounds=Bounds(0.0, np.inf), options=options)
            if np.isfinite(result.x).all() and result.x.max() > 0:
                x = result.x / result.x.mean()
    except SearchDeadline:
        pass
    return normalize_heights(context["best"]), context["score"]


def fresh_shape(n, rng, family):
    """Generate nonnegative heights without assuming symmetry."""
    x = (np.arange(n) + 0.5) / n
    if family == "blocks":
        a, b = rng.uniform(0.035, 0.06), rng.uniform(0.16, 0.225)
        c, d = rng.uniform(0.41, 0.47), rng.uniform(0.59, 0.65)
        h = (x < a).astype(float)
        h *= n * rng.uniform(0.15, 0.19) / h.sum()
        h[(b <= x) & (x < c)] = rng.uniform(0.53, 0.91)
        width = rng.uniform(0.035, 0.065)
        h[(c - width <= x) & (x < c)] = rng.uniform(1.75, 2.65)
        h[(c + 0.035 <= x) & (x < d)] = rng.uniform(0.10, 0.42)
        h[x >= d] = 1.45
        h *= rng.lognormal(0.0, 0.23, n)
    elif family == "prefix":
        # Coefficients of (1-z)^(-1/2) have constant self-convolution up to the cut.
        width, gap = rng.uniform(0.018, 0.070), rng.uniform(0.10, 0.26)
        mass = rng.uniform(0.12, 0.22)
        size = max(1, np.count_nonzero(x < width))
        prefix = np.cumprod(np.r_[1.0, 1.0 - 0.5 / np.arange(1, size)])
        h = np.zeros(n)
        h[:size] = mass * prefix / prefix.sum()
        tail = rng.lognormal(0.0, 0.5, np.count_nonzero(x > gap))
        h[x > gap] = (1 - mass) * tail / tail.sum()
    else:
        h = rng.lognormal(0.0, 0.7, n)
    return normalize_heights(h)


def perturb(h, rng):
    """Move a block or inject mass into it, including previously empty cells."""
    candidate = h.copy()
    n = len(h)
    width = int(rng.integers(1, max(2, n // 16)))
    start = int(rng.integers(n - width + 1))
    block = candidate[start:start + width]
    if rng.random() < 0.5:
        target = int(rng.integers(n - width + 1))
        moved = block * rng.uniform(0.1, 1.0)
        block -= moved
        candidate[target:target + width] += moved
    else:
        block *= np.exp(rng.normal(0.0, 0.2))
        block += rng.uniform(0.01, 0.3) * h.mean()
    return normalize_heights(candidate)


def explore(rng, deadline):
    """Keep one finalist per family through three rounds of grid doubling."""
    finalists = {}
    for family in ("blocks", "prefix", "random", "blocks", "prefix", "blocks") * 2:
        if time.monotonic() >= deadline:
            return
        h, score = polish(fresh_shape(512, rng, family), deadline)
        if family not in finalists or score < finalists[family][1]:
            finalists[family] = h, score
            yield h, score

    for _ in range(3):
        for family in finalists:
            if time.monotonic() >= deadline:
                return
            # Repetition preserves the exact score before reoptimization.
            h, score = polish(np.repeat(finalists[family][0], 2), deadline, mode="lift")
            finalists[family] = h, score
            yield h, score


def propose_candidate(seed=42, budget_s=BUDGET_SECONDS, **kwargs):
    """Return the best measured candidate before the deadline, including the parent."""
    started = time.monotonic()
    budget = max(0.0, float(budget_s))
    deadline = started + max(0.0, budget - min(5.0, max(0.1, 0.03 * budget)))
    parent = np.asarray(globals().get("height_sequence_1", np.ones(128)), dtype=np.float64)
    if parent.ndim != 1 or not 1 <= len(parent) <= MAX_POINTS or not np.isfinite(parent).all():
        parent = np.ones(128)
    # Match the authoritative evaluator's clipping before applying scale invariance.
    best = normalize_heights(np.clip(parent, 0.0, 1000.0))
    best_score = fast_score(best)
    if time.monotonic() >= deadline:
        return best.tolist()

    # The sandbox calls us without arguments. Vary the stream with the supplied parent.
    rng = np.random.default_rng([seed, len(parent), int(np.clip(parent[0], 0, 1000) * 1e9)])
    stage = 0
    while time.monotonic() + 0.05 < deadline:
        # Revisit independent starts even after finding a strong parent.
        if stage % 3 == 0:
            end = min(deadline, time.monotonic() + min(45.0, 0.5 * budget))
            for candidate, score in explore(rng, end):
                if score < best_score:
                    best, best_score = candidate, score
        if time.monotonic() >= deadline:
            break
        candidate, mode = best, "fine"
        if stage % 3 == 1 and 2 * len(best) <= MAX_POINTS:
            candidate, mode = np.repeat(best, 2), "lift"
        elif stage % 3 == 2:
            candidate = perturb(best, rng)
        end = min(deadline, time.monotonic() + 30.0)
        candidate, score = polish(candidate, end, mode=mode)
        if score < best_score - 1e-12:
            best, best_score = candidate, score
        print(f"AC1 stage={stage} n={len(best)} score={best_score:.6f} "
              f"elapsed={time.monotonic() - started:.1f}s", flush=True)
        stage += 1
    print(f"AC1 best n={len(best)} score={best_score:.6f}", flush=True)
    return best.tolist()
