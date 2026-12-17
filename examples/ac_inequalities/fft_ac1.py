"""Search from simple heights with FFT minimax refinement and basin restarts."""

import time
import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from scipy.optimize import Bounds, linprog, minimize, minimize_scalar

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


def polish(h, deadline, fine=False):
    x = normalize_heights(h)
    x /= x.mean()
    context = {"deadline": deadline, "nfft": next_fast_len(2 * len(x) - 1),
               "best": x.copy(), "score": fast_score(x)}
    temperatures = ((1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9)
                    if fine else (0.02, 0.005, 0.001, 2e-4, 4e-5, 8e-6, 1e-6))
    try:
        for temperature in temperatures:
            context["temperature"] = temperature
            result = minimize(minimax_objective, x, args=(context,), jac=True,
                              method="L-BFGS-B", bounds=Bounds(0.0, np.inf),
                              options={"maxiter": 450, "maxcor": 10,
                                       "ftol": 1e-15, "gtol": 1e-10, "maxls": 30})
            if np.isfinite(result.x).all() and result.x.max() > 0:
                x = result.x / result.x.mean()
    except SearchDeadline:
        pass
    return normalize_heights(context["best"]), context["score"]


def line_score(t, base, linear, quadratic, n):
    return float(2.0 * np.max(base + t * linear + t * t * quadratic) / n)


def coarse_lp(h, deadline):
    """Use the convolution LP only on a bounded coarse grid (at most 512 cells)."""
    if len(h) > 512:
        return h, fast_score(h)
    x = normalize_heights(h)
    x /= x.mean()
    n = len(x)
    nfft = next_fast_len(2 * n - 1)
    lags = np.arange(2 * n - 1)[:, None] - np.arange(n)[None, :]
    valid = (lags >= 0) & (lags < n)
    indices = np.clip(lags, 0, n - 1)
    best, best_score = x.copy(), fast_score(x)
    while time.monotonic() + 0.05 < deadline:
        spectrum = rfft(x, nfft)
        conv = irfft(spectrum * spectrum, nfft)[:2 * n - 1]
        result = linprog(-np.ones(n), A_ub=x[indices] * valid,
                         b_ub=np.full(2 * n - 1, conv.max()), bounds=(0.0, None),
                         method="highs", options={"time_limit": max(0.01, min(2.0, deadline - time.monotonic()))})
        if not result.success or result.x.sum() <= 0:
            break
        direction = result.x * (n / result.x.sum()) - x
        delta = rfft(direction, nfft)
        linear = irfft(2 * spectrum * delta, nfft)[:2 * n - 1]
        quadratic = irfft(delta * delta, nfft)[:2 * n - 1]
        step = minimize_scalar(line_score, args=(conv, linear, quadratic, n),
                               bounds=(0.0, 1.0), method="bounded",
                               options={"xatol": 1e-8, "maxiter": 45})
        previous = fast_score(x)
        if step.fun >= previous - 1e-12:
            break
        x += float(step.x) * direction
        if step.fun < best_score:
            best, best_score = x.copy(), float(step.fun)
    return normalize_heights(best), best_score


def perturb(h, rng):
    candidate = h.copy()
    n = len(h)
    # Change a block's mass or move mass between adjacent cells; do not impose symmetry.
    if rng.random() < 0.5:
        width = int(rng.integers(1, max(2, n // 8)))
        start = int(rng.integers(0, n - width + 1))
        candidate[start:start + width] *= np.exp(rng.normal(0.0, 0.2))
    else:
        parity = int(rng.integers(2))
        left = np.arange(parity, n - 1, 2)
        transfer = rng.uniform(-0.15, 0.15, len(left))
        transfer *= np.minimum(candidate[left], candidate[left + 1])
        candidate[left] += transfer
        candidate[left + 1] -= transfer
    return normalize_heights(candidate)


def fresh_shape(n, rng, attempt):
    x = (np.arange(n) + 0.5) / n
    if attempt % 3 == 0:
        h = rng.lognormal(0.0, 0.7, n)
    elif attempt % 3 == 1:
        h = x ** (-rng.uniform(0.15, 0.8))
        h += rng.uniform(0.0, 1.0) * (1 - x) ** (-rng.uniform(0.15, 0.8))
        h *= rng.uniform(0.7, 1.3, n)
    else:
        knots = rng.uniform(0.0, 2.0, 12)
        h = np.interp(x, np.linspace(0.0, 1.0, len(knots)), knots)
        h *= rng.uniform(0.8, 1.2, n)
        start = int(rng.integers(0, n // 2))
        h[start:start + int(rng.integers(1, n // 4))] = 0.0
    return normalize_heights(h)


def propose_candidate(seed=42, budget_s=BUDGET_SECONDS, **kwargs):
    """Return the best measured candidate before the deadline, including the parent."""
    started = time.monotonic()
    budget = max(0.0, float(budget_s))
    deadline = started + max(0.0, budget - min(5.0, max(0.1, 0.03 * budget)))
    rng = np.random.default_rng(seed)
    parent = np.asarray(globals().get("height_sequence_1", np.ones(128)), dtype=np.float64)
    if parent.ndim != 1 or not 1 <= len(parent) <= MAX_POINTS:
        parent = np.ones(128)
    # Match the authoritative evaluator's clipping before applying scale invariance.
    best = normalize_heights(np.clip(parent, 0.0, 1000.0))
    best_score = fast_score(best)
    if time.monotonic() >= deadline:
        return best.tolist()

    # Cheap independent basins when the supplied parent is still a simple construction.
    coarse_deadline = min(deadline, started + 0.25 * budget) if best_score > 1.505 else started
    attempt = 0
    while time.monotonic() < coarse_deadline:
        n = (256, 512, 1024)[(attempt // 3) % 3]
        candidate = (perturb(best, rng) if attempt >= 4 and attempt % 2 == 0 and len(best) <= 2048
                     else fresh_shape(n, rng, attempt))
        end = min(coarse_deadline, time.monotonic() + max(0.2, min(4.0, budget / 20)))
        candidate, score = polish(candidate, end)
        candidate, score = coarse_lp(candidate, min(coarse_deadline, time.monotonic() + 3.0))
        if score < best_score:
            best, best_score = candidate, score
        if attempt % 5 == 0:
            print(f"AC1 basin={attempt} n={len(best)} score={best_score:.14f}", flush=True)
        attempt += 1

    stage = 0
    while time.monotonic() + 0.1 < deadline:
        candidate = best.copy()
        if stage % 3 == 1 and 2 * len(best) <= MAX_POINTS:
            # Uniform repetition represents the same step function before refinement.
            candidate = np.repeat(candidate, 2)
        elif stage % 3 == 2:
            candidate = perturb(candidate, rng)
        remaining = deadline - time.monotonic()
        end = min(deadline, time.monotonic() + max(0.1, min(30.0, remaining / 3)))
        candidate, score = polish(candidate, end, fine=(stage % 3 == 0))
        if len(candidate) <= 512 and time.monotonic() < end:
            candidate, score = coarse_lp(candidate, end)
        if score < best_score - 1e-12:
            best, best_score = candidate, score
        print(f"AC1 stage={stage} n={len(best)} score={best_score:.14f} "
              f"elapsed={time.monotonic() - started:.1f}s", flush=True)
        stage += 1
    print(f"AC1 best n={len(best)} score={best_score:.14f}", flush=True)
    return best.tolist()
