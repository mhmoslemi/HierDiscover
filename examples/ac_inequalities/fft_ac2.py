"""Search from simple heights using FFTs, Dinkelbach refinement, and support moves."""

import time
import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from scipy.optimize import Bounds, minimize

BUDGET_SECONDS = 1400.0
MAX_POINTS = 600_000


class SearchDeadline(Exception):
    pass


def normalize_heights(heights):
    h = np.maximum(np.asarray(heights, dtype=np.float64), 0.0)
    if h.ndim != 1 or not h.size or not np.isfinite(h).all() or h.max() <= 0:
        return np.ones(128, dtype=np.float64)
    return h / h.max()


def convolution_terms(h, nfft):
    spectrum = rfft(h, nfft)
    conv = irfft(spectrum * spectrum, nfft)[:2 * len(h) - 1]
    numerator = (2 * np.dot(conv, conv) + np.dot(conv[:-1], conv[1:])) / 3.0
    score = numerator / (h.sum() ** 2 * conv.max())
    return spectrum, conv, float(score)


def fast_score(h):
    return convolution_terms(h, next_fast_len(2 * len(h) - 1))[2]


def fractional_objective(h, context):
    """Dinkelbach objective on fixed-mass heights, with an FFT analytic gradient."""
    if time.monotonic() >= context["deadline"]:
        raise SearchDeadline
    n = len(h)
    mass = float(h.sum())
    if mass <= 1e-100:
        return 1e10, -np.ones_like(h)
    normalized = h * (n / mass)
    spectrum, conv, score = convolution_terms(normalized, context["nfft"])
    if np.isfinite(score) and score > context["score"]:
        context["score"], context["best"] = score, normalized.copy()
    g = conv / n
    numerator = (2 * np.dot(g, g) + np.dot(g[:-1], g[1:])) / (3.0 * n)
    peak = float(g.max())
    temperature = context["temperature"]
    weights = np.exp((g - peak) / temperature)
    total = float(weights.sum())
    weights /= total
    smooth_peak = peak + temperature * np.log(total)
    numerator_gradient = 4 * g
    numerator_gradient[:-1] += g[1:]
    numerator_gradient[1:] += g[:-1]
    numerator_gradient /= 3.0 * n
    derivative = context["ratio"] * weights - numerator_gradient
    gradient = (2.0 / n) * irfft(
        rfft(derivative, context["nfft"]) * spectrum.conj(), context["nfft"])[:n]
    # Differentiate the fixed-mass normalization as well as the convolution.
    gradient = (n / mass) * (gradient - np.dot(gradient, normalized) / n)
    return float(context["ratio"] * smooth_peak - numerator), gradient


def polish(h, deadline, fine=False):
    x = normalize_heights(h)
    x /= x.mean()
    score = fast_score(x)
    context = {"deadline": deadline, "nfft": next_fast_len(2 * len(x) - 1),
               "best": x.copy(), "score": score, "ratio": score}
    temperatures = ((1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9)
                    if fine else (0.01, 0.002, 4e-4, 8e-5, 1e-5, 1e-6))
    try:
        for temperature in temperatures:
            context["temperature"] = temperature
            for _ in range(3):
                previous = context["score"]
                context["ratio"] = previous
                result = minimize(fractional_objective, x, args=(context,), jac=True,
                                  method="L-BFGS-B", bounds=Bounds(0.0, np.inf),
                                  options={"maxiter": 400, "maxcor": 10,
                                           "ftol": 1e-15, "gtol": 1e-11, "maxls": 30})
                if np.isfinite(result.x).all() and result.x.max() > 0:
                    x = result.x / result.x.mean()
                if context["score"] - previous < 1e-10:
                    break
    except SearchDeadline:
        pass
    answer = normalize_heights(context["best"])
    support = np.flatnonzero(answer > 0)
    # Only exterior zeros are removed. This preserves AC2 exactly and frees resolution.
    answer = answer[support[0]:support[-1] + 1]
    return answer, fast_score(answer)


def fresh_shape(n, rng, attempt):
    """Generate fresh shapes algorithmically; no reference heights are embedded."""
    h = rng.lognormal(0.0, 0.8, n)
    if attempt % 3 == 1:
        period = int(rng.integers(4, max(5, n // 12)))
        width = int(rng.integers(1, period))
        phase = int(rng.integers(period))
        h *= ((np.arange(n) + phase) % period < width)
        x = (np.arange(n) + 0.5) / n
        h *= np.exp(rng.uniform(-3.0, 3.0) * x)
        # Vary the position and mass of one additional block independently of the comb.
        start = int(rng.integers(0, n))
        stop = min(n, start + max(1, n // 12))
        h[start:stop] += rng.uniform(0.0, 3.0)
    elif attempt % 3 == 2:
        x = (np.arange(n) + 0.5) / n
        cut = rng.uniform(0.55, 0.8)
        block_start = rng.uniform(max(0.8, cut + 0.05), 0.97)
        ramp = x ** rng.uniform(0.3, 3.0) * np.exp(-rng.uniform(1.0, 8.0) * x)
        ramp[x >= cut] = 0.0
        block = np.zeros(n)
        block[x >= block_start] = rng.uniform(0.8, 1.2, np.count_nonzero(x >= block_start))
        if attempt % 2:
            period = int(rng.integers(4, max(5, n // 20)))
            width = int(rng.integers(1, max(2, period // 2)))
            mask = (np.arange(n) + int(rng.integers(period))) % period < width
            ramp *= mask
            block *= mask
        if ramp.sum() > 0 and block.sum() > 0:
            mass = rng.uniform(0.18, 0.4)
            h = (1 - mass) * ramp / ramp.sum() + mass * block / block.sum()
    return normalize_heights(h)


def move_support(h, rng):
    candidate = h.copy()
    n = len(h)
    width = int(rng.integers(1, max(2, n // 20)))
    start = int(rng.integers(0, n - width + 1))
    stop = start + width
    if rng.random() < 0.5:
        # A block translation changes support; a bounded optimizer then repairs overlaps.
        shift = int(rng.integers(-max(1, width), max(2, width + 1)))
        target = min(max(0, start + shift), n - width)
        block = candidate[start:stop].copy()
        candidate[start:stop] = 0.0
        candidate[target:target + width] += block
    else:
        candidate[start:stop] *= np.exp(rng.normal(0.0, 0.2))
        # Permit activation of exact zeros as well as refinement of existing support.
        candidate[start:stop] += rng.uniform(0.0, 0.005) * candidate.max()
    return normalize_heights(candidate)


def construct_function(seed=42, budget_s=BUDGET_SECONDS, **kwargs):
    """Improve a parent or a simple seed and return the best heights by the deadline."""
    started = time.monotonic()
    budget = max(0.0, float(budget_s))
    deadline = started + max(0.0, budget - min(5.0, max(0.1, 0.03 * budget)))
    rng = np.random.default_rng(seed)
    parent = np.asarray(globals().get("height_sequence_1", np.ones(128)), dtype=np.float64)
    if parent.ndim != 1 or not 1 <= len(parent) <= MAX_POINTS:
        parent = np.ones(128)
    best = normalize_heights(np.clip(parent, 0.0, 1000.0))
    best_score = fast_score(best)
    if time.monotonic() >= deadline:
        return best.tolist()

    coarse_deadline = min(deadline, started + 0.3 * budget) if best_score < 0.95 else started
    attempt = 0
    while time.monotonic() < coarse_deadline:
        n = (256, 512, 1024, 2048, 4096)[attempt % 5]
        candidate = (move_support(best, rng) if attempt >= 5 and attempt % 3 == 0 and len(best) <= 4096
                     else fresh_shape(n, rng, attempt))
        end = min(coarse_deadline, time.monotonic() + max(0.2, min(6.0, budget / 15)))
        candidate, score = polish(candidate, end)
        if score > best_score + 1e-12:
            best, best_score = candidate, score
        if attempt % 10 == 0:
            print(f"AC2 basin={attempt} n={len(best)} score={best_score:.14f}", flush=True)
        attempt += 1

    stage = 0
    while time.monotonic() + 0.1 < deadline:
        candidate = best.copy()
        if stage % 3 == 1 and 2 * len(best) <= MAX_POINTS:
            candidate = np.repeat(candidate, 2)
        elif stage % 3 == 2:
            candidate = move_support(candidate, rng)
        remaining = deadline - time.monotonic()
        end = min(deadline, time.monotonic() + max(0.1, min(40.0, remaining / 3)))
        candidate, score = polish(candidate, end, fine=(stage % 3 == 0))
        if score > best_score + 1e-12:
            best, best_score = candidate, score
        print(f"AC2 stage={stage} n={len(best)} score={best_score:.14f} "
              f"elapsed={time.monotonic() - started:.1f}s", flush=True)
        stage += 1
    print(f"AC2 best n={len(best)} score={best_score:.14f}", flush=True)
    return best.tolist()
