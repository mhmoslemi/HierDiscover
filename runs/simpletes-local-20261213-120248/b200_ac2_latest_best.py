# Remote source: runs/ac2-hinge-1212-0723-triout100/step38/step38.best.json
# Recorded score: 0.9513833344178597
```python
"""
construct_function – maximise the lower‑bound
C = ||h*h||₂² / (||h*h||₁·||h*h||∞)

The optimiser works in three stages:

1. **Diverse seeding** – many candidate step‑functions of size N≈5·10⁵ are
   generated (random Fourier, binary masks, periodic block patterns,
   spike‑trains, etc.) and the fastest FFT‑based surrogate C is used to keep
   the best few.

2. **Gradient ascent** – a custom Adam optimiser maximises the exact
   log‑C while simultaneously penalising two undesirable features of the
   auto‑convolution:
        • curvature (second differences) – encourages a flat top,
        • deviation from the mean on the central part of the convolution –
          directly pushes the convolution towards a constant level.
   The two penalties are linearly annealed to zero, a small amount of Gaussian
   noise is injected and the heights are kept normalised (scale‑invariant).

3. **Polishing** – the best candidate is refined with L‑BFGS‑B on the exact
   log‑C and finally with a short simulated‑annealing walk.

The whole routine respects a ≈950 s wall‑time budget, stores the best
sequence in the global variable ``height_sequence_1`` and returns it as a
plain Python list.
"""

import time
from typing import List, Tuple

import numpy as np
import scipy.optimize

# ----------------------------------------------------------------------
# Global RNG (fixed seed for reproducibility)
# ----------------------------------------------------------------------
_rng = np.random.default_rng(123456789)


# ----------------------------------------------------------------------
# Low‑level FFT‑based convolution utilities
# ----------------------------------------------------------------------
def _next_pow2(x: int) -> int:
    """Smallest power of two ≥ x."""
    return 1 << (x - 1).bit_length()


def _conv_full_fft(a: np.ndarray, fft_len: int) -> np.ndarray:
    """Linear convolution a * a using an FFT of length ``fft_len``."""
    A = np.fft.rfft(a, n=fft_len)
    conv = np.fft.irfft(A * A, n=fft_len)[: 2 * a.size - 1]
    return conv


def _grad_h_from_conv_grad(
    h: np.ndarray, g_conv: np.ndarray, fft_len: int
) -> np.ndarray:
    """
    Chain‑rule: ∂L/∂h for a convolution conv = h*h.
    ``g_conv`` = ∂L/∂conv.
    """
    rev_h = h[::-1]
    G = np.fft.rfft(g_conv, n=fft_len)
    R = np.fft.rfft(rev_h, n=fft_len)
    full = np.fft.irfft(G * R, n=fft_len)[: len(g_conv) + len(rev_h) - 1]
    start = len(rev_h) - 1
    grad = full[start : start + len(h)]
    return 2.0 * grad


# ----------------------------------------------------------------------
# Fast surrogate for the lower‑bound (identical up to rounding)
# ----------------------------------------------------------------------
def _compute_C(h: np.ndarray) -> float:
    """Fast evaluation of the official lower‑bound using FFT (identical up to rounding)."""
    conv = _conv_full_fft(h, _next_pow2(2 * h.size - 1))
    M = conv.size
    dx = 1.0 / (M + 1)
    y = np.empty(M + 2, dtype=conv.dtype)
    y[0] = 0.0
    y[1:-1] = conv
    y[-1] = 0.0
    lhs = y[:-1]
    rhs = y[1:]
    l2_sq = (dx / 3.0) * np.sum(lhs * lhs + lhs * rhs + rhs * rhs)
    norm1 = np.sum(conv) / (M + 1)
    norminf = np.max(conv)
    if norm1 * norminf == 0.0:
        return 0.0
    return l2_sq / (norm1 * norminf)


# ----------------------------------------------------------------------
# Exact log‑C and its gradient w.r.t. the heights
# ----------------------------------------------------------------------
def _logC_and_grad_exact(
    h: np.ndarray, fft_len: int
) -> Tuple[float, np.ndarray]:
    """Exact log‑C together with its gradient."""
    conv = _conv_full_fft(h, fft_len)
    M = conv.size
    if M == 0:
        return -np.inf, np.zeros_like(h)

    c_max = conv.max()
    S = conv.sum()
    if S <= 0.0 or c_max <= 0.0:
        return -np.inf, np.zeros_like(h)

    Q = np.dot(conv, conv)               # Σ c_i²
    P = np.dot(conv[:-1], conv[1:])       # Σ c_i c_{i+1}
    A = 2.0 * Q + P
    if A <= 0.0:
        return -np.inf, np.zeros_like(h)

    logC = np.log(A) - np.log(c_max) - np.log(S)

    # --- gradient w.r.t. the convolution ------------------------------
    left = np.concatenate(([0.0], conv[:-1]))
    right = np.concatenate((conv[1:], [0.0]))
    dA = 4.0 * conv + left + right                         # 4c_i + c_{i-1}+c_{i+1}

    mask = (conv == c_max)
    tie_weight = mask.astype(float) / max(1, mask.sum())
    grad_c = dA / A - 1.0 / S - tie_weight / c_max          # ∂logC/∂c_i

    # --- back‑propagation to the heights ------------------------------
    grad_h = _grad_h_from_conv_grad(h, grad_c, fft_len)    # ∂logC/∂h
    return logC, grad_h


# ----------------------------------------------------------------------
# Curvature of a signal (∑(Δc)²) and its gradient w.r.t. the convolution
# ----------------------------------------------------------------------
def _curvature(c: np.ndarray) -> float:
    """∑ (c[i+1] - c[i])²."""
    d = np.diff(c)
    return float(np.sum(d * d))


def _grad_curvature_c(c: np.ndarray) -> np.ndarray:
    """
    Gradient of the curvature term w.r.t. the convolution ``c``.
    For interior points it is 2·(2c_i – c_{i-1} – c_{i+1}).
    """
    left = np.concatenate(([0.0], c[:-1]))
    right = np.concatenate((c[1:], [0.0]))
    return 2.0 * (2.0 * c - left - right)


# ----------------------------------------------------------------------
# Flatness (variance) penalty on the *central* part of the convolution
# ----------------------------------------------------------------------
def _grad_flatness_c(conv: np.ndarray, N: int) -> np.ndarray:
    """
    Gradient of the flatness penalty  ∑_{i∈center} (c_i-μ)²   w.r.t. ``c``.
    The central region excludes the outer ``margin`` samples where the
    convolution is necessarily smaller due to edge effects.
    """
    M = conv.size
    margin = max(1, N // 10)               # ignore ~10 % on each side
    start = margin
    end = M - margin
    if start >= end:                       # fallback – use whole vector
        start, end = 0, M
    central = conv[start:end]
    mean_val = central.mean()
    grad = np.zeros_like(conv)
    grad[start:end] = 2.0 * (central - mean_val)
    return grad


# ----------------------------------------------------------------------
# Adam optimiser (descent – we feed a *negative* gradient to ascend)
# ----------------------------------------------------------------------
class Adam:
    """Bias‑corrected Adam optimiser (per‑parameter)."""

    def __init__(
        self,
        shape: Tuple[int, ...],
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        self.m = np.zeros(shape, dtype=np.float64)
        self.v = np.zeros(shape, dtype=np.float64)
        self.t = 0
        self.lr = lr
        self.b1 = beta1
        self.b2 = beta2
        self.eps = eps

    def step(self, params: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """Perform a *descent* step (params ← params – …)."""
        self.t += 1
        self.m = self.b1 * self.m + (1.0 - self.b1) * grad
        self.v = self.b2 * self.v + (1.0 - self.b2) * (grad * grad)

        m_hat = self.m / (1.0 - self.b1 ** self.t)
        v_hat = self.v / (1.0 - self.b2 ** self.t)

        update = self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return params - update


# ----------------------------------------------------------------------
# Gradient ascent on log‑C + (curvature + flatness) regularisers
# ----------------------------------------------------------------------
def _ascent_logC_multi(
    u: np.ndarray,
    N: int,
    fft_len: int,
    lr_start: float,
    lr_end: float,
    lambda_curv_start: float,
    lambda_curv_end: float,
    lambda_flat_start: float,
    lambda_flat_end: float,
    report_every: int,
    deadline: float,
    *,
    symmetric: bool = False,
    noise_scale: float = 0.0,
    noise_every: int = 0,
    grad_clip: float = None,
) -> Tuple[np.ndarray, float]:
    """
    Adam ascent on the exact log‑C with curvature and flatness penalties.
    ``lambda_*`` are linearly annealed from start to end values.
    """
    opt = Adam(shape=u.shape, lr=lr_start)

    best_h = np.exp(u)
    best_h /= max(1e-12, best_h.max())
    best_score = _compute_C(best_h)

    t0 = time.time()
    it = 0
    while time.time() < deadline:
        it += 1

        # ----- exponentiate & renormalise (scale invariance) -----
        h = np.exp(u)
        mx = h.max()
        if mx > 0.0:
            h = h / mx
            u = u - np.max(u)

        # ----- optional symmetry projection -----
        if symmetric:
            h = (h + h[::-1]) * 0.5
            u = np.log(h + 1e-12)

        # ----- exact log‑C and its gradient w.r.t. h -----
        logC, grad_logC = _logC_and_grad_exact(h, fft_len)

        # ----- convolution (used by both penalties) -----
        conv = _conv_full_fft(h, fft_len)

        # ----- curvature penalty gradient -----
        curv_grad_c = _grad_curvature_c(conv)
        grad_curv_h = _grad_h_from_conv_grad(h, curv_grad_c, fft_len)

        # ----- flatness penalty gradient -----
        flat_grad_c = _grad_flatness_c(conv, N)
        grad_flat_h = _grad_h_from_conv_grad(h, flat_grad_c, fft_len)

        # ----- linear annealing of both λ's -----
        prog = (time.time() - t0) / max(1e-12, deadline - t0)
        lam_curv = lambda_curv_start * (1.0 - prog) + lambda_curv_end * prog
        lam_flat = lambda_flat_start * (1.0 - prog) + lambda_flat_end * prog

        # ----- combined ascent direction -----
        grad_h = grad_logC - lam_curv * grad_curv_h - lam_flat * grad_flat_h

        # ----- optional gradient clipping -----
        if grad_clip is not None:
            norm = np.linalg.norm(grad_h)
            if norm > grad_clip:
                grad_h = grad_h * (grad_clip / norm)

        # ----- linear learning‑rate decay -----
        opt.lr = lr_start * (1.0 - prog) + lr_end * prog

        # ----- Adam ascent step (Adam does descent → we feed –grad) -----
        grad_u = grad_h * h                      # chain rule: ∂/∂u = ∂/∂h · dh/du, dh/du = h
        u = opt.step(u, -grad_u)

        # ----- optional Gaussian noise injection -----
        if noise_every > 0 and it % noise_every == 0:
            cur_noise = max(0.0, noise_scale * (1.0 - prog))
            if cur_noise > 0.0:
                u += _rng.normal(scale=cur_noise, size=u.shape)

        # ----- reporting -----
        if (it % report_every) == 0 or time.time() > deadline - 0.01:
            cur_h = np.exp(u)
            cur_h /= max(1e-12, cur_h.max())
            cur_score = _compute_C(cur_h)
            if cur_score > best_score:
                best_score, best_h = cur_score, cur_h.copy()
                print(
                    f"[Ascent] iter {it:7d}  C≈{best_score:.6f}"
                    f"  λc={lam_curv:.4f}  λf={lam_flat:.4f}"
                )
    return best_h, best_score


# ----------------------------------------------------------------------
# L‑BFGS‑B polishing (exact log C)
# ----------------------------------------------------------------------
def _lbfgs_obj_and_grad(x: np.ndarray, fft_len: int) -> Tuple[float, np.ndarray]:
    """Objective for L‑BFGS‑B – returns (‑logC, ‑grad) because the optimiser minimises."""
    h = x.copy()
    mx = h.max()
    if mx > 0.0:
        h = h / mx
    logC, grad_h = _logC_and_grad_exact(h, fft_len)
    return -logC, -grad_h


def _polish_lbfgs(
    h_start: np.ndarray,
    fft_len: int,
    maxiter: int,
    deadline: float,
) -> Tuple[np.ndarray, float]:
    """Run L‑BFGS‑B on the exact log‑C objective."""
    bounds = [(0.0, 1000.0)] * h_start.size
    best_h = h_start.copy()
    best_score = _compute_C(best_h)
    remaining = maxiter

    while time.time() < deadline and remaining > 0:
        res = scipy.optimize.minimize(
            _lbfgs_obj_and_grad,
            best_h,
            args=(fft_len,),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": remaining, "disp": False},
        )
        h_opt = np.clip(res.x, 0.0, 1000.0)
        mx = h_opt.max()
        if mx > 0.0:
            h_opt = h_opt / mx
        score = _compute_C(h_opt)

        if score > best_score:
            best_score, best_h = score, h_opt.copy()
            print(f"[L‑BFGS] improved C≈{best_score:.6f}")

        remaining = max(0, remaining - res.nit)

    return best_h, best_score


# ----------------------------------------------------------------------
# Simulated‑annealing hill‑climb (final polishing)
# ----------------------------------------------------------------------
def _annealing_hillclimb(h_start: np.ndarray, deadline: float) -> Tuple[np.ndarray, float]:
    cur_h = h_start.copy()
    cur_score = _compute_C(cur_h)
    best_h, best_score = cur_h.copy(), cur_score

    start = time.time()
    total = deadline - start
    if total <= 0.0:
        return best_h, best_score

    init_temp = 0.04 * max(1.0, cur_h.max()) + 0.02

    while time.time() < deadline:
        elapsed = time.time() - start
        frac = 1.0 - elapsed / total
        scale = max(5e-3, frac * 0.07)

        cand = np.clip(cur_h + _rng.normal(scale=scale, size=cur_h.size), 0.0, 1000.0)
        mx = cand.max()
        if mx > 0.0:
            cand = cand / mx
        cand_score = _compute_C(cand)

        T = init_temp * frac
        if cand_score > cur_score:
            accept = True
        else:
            prob = np.exp((cand_score - cur_score) / max(T, 1e-12))
            accept = _rng.random() < prob

        if accept:
            cur_h, cur_score = cand, cand_score
            if cand_score > best_score:
                best_h, best_score = cand, cand_score
                print(f"[Anneal] new best C≈{best_score:.6f}")

    return best_h, best_score


# ----------------------------------------------------------------------
# Seed generation – a broad pool of initial patterns
# ----------------------------------------------------------------------
def _random_fourier_seed(N: int) -> np.ndarray:
    """Low‑frequency random Fourier series, exponentiated to enforce positivity."""
    K = _rng.integers(3, 10)
    freqs = _rng.integers(1, 30, size=K)
    amps = _rng.uniform(-2.5, 2.5, size=K)
    phases = _rng.uniform(0, 2 * np.pi, size=K)
    x = np.linspace(0.0, 1.0, N, endpoint=False)
    shape = np.zeros(N, dtype=np.float64)
    for a, f, p in zip(amps, freqs, phases):
        shape += a * np.cos(2 * np.pi * f * x + p)
    shape = np.exp(shape - shape.max())
    shape /= shape.max()
    return shape


def _dense_binary_mask(N: int, density: float) -> np.ndarray:
    """Binary mask with a given density (0 < density ≤ 1)."""
    mask = (_rng.random(N) < density).astype(float)
    return mask


def _block_mask(N: int) -> np.ndarray:
    """Multi‑block mask: a few contiguous intervals filled with a constant height."""
    mask = np.zeros(N, dtype=np.float64)
    num_blocks = _rng.integers(2, 6)  # 2 … 5 blocks
    for _ in range(num_blocks):
        length = _rng.integers(10, min(200, N // 2))
        start = _rng.integers(0, max(1, N - length + 1))
        height = _rng.uniform(0.5, 1.0)
        mask[start:start + length] = height
    return mask


def _periodic_block_seed(N: int) -> np.ndarray:
    """Periodic block‑gap pattern – tends to flatten the auto‑convolution."""
    block_len = _rng.integers(20, min(300, N // 4))
    gap_len = _rng.integers(5, min(200, N // 4))
    height = _rng.uniform(0.5, 1.0)
    pattern = np.concatenate((np.full(block_len, height), np.zeros(gap_len)))
    repeats = (N // pattern.size) + 1
    seq = np.tile(pattern, repeats)[:N]
    return seq


def _random_spike_train(N: int) -> np.ndarray:
    """Sparse random spikes with random amplitudes."""
    num_spikes = _rng.integers(N // 100, N // 10)
    seq = np.zeros(N, dtype=np.float64)
    positions = _rng.choice(N, size=num_spikes, replace=False)
    heights = _rng.uniform(0.5, 1.0, size=num_spikes)
    seq[positions] = heights
    return seq


def _upsample(arr: np.ndarray, new_len: int) -> np.ndarray:
    """Linear up‑sample ``arr`` to ``new_len`` points."""
    old_len = arr.size
    if new_len == old_len:
        return arr.copy()
    if new_len % old_len == 0:
        return np.repeat(arr, new_len // old_len)
    old_x = np.linspace(0.0, 1.0, old_len)
    new_x = np.linspace(0.0, 1.0, new_len)
    return np.interp(new_x, old_x, arr)


def _make_seeds(N: int) -> List[np.ndarray]:
    """Create a diverse set of high‑resolution candidate vectors."""
    seeds: List[np.ndarray] = []

    # 1. Uniform random
    seeds.append(_rng.random(N))

    # 2. Gaussian random, absolute value
    seeds.append(np.abs(_rng.normal(loc=0.5, scale=0.2, size=N)))

    # 3. Sinusoidal families
    x = np.linspace(0.0, 1.0, N, endpoint=False)
    for a in (0.5, 1.0, 1.5, 2.0):
        seeds.append(np.sin(np.pi * x) ** a)                     # centre
        seeds.append(np.abs(np.cos(np.pi * (x - 0.5))) ** a)     # edge

    # 4. Dense binary masks
    for d in (0.3, 0.45, 0.6, 0.75):
        seeds.append(_dense_binary_mask(N, d))

    # 5. Random Fourier series
    for _ in range(8):
        seeds.append(_random_fourier_seed(N))

    # 6. Simple multi‑block masks
    for _ in range(6):
        seeds.append(_block_mask(N))

    # 7. Periodic block‑gap patterns
    for _ in range(4):
        seeds.append(_periodic_block_seed(N))

    # 8. Random spike trains
    for _ in range(4):
        seeds.append(_random_spike_train(N))

    # 9. If a previous best exists, up‑sample it (helps to transfer knowledge)
    if "height_sequence_1" in globals():
        prev = np.asarray(height_sequence_1, dtype=np.float64)
        prev = np.clip(prev, 0.0, 1000.0)
        mx = prev.max()
        if mx > 0.0:
            prev = prev / mx
        prev = _upsample(prev, N)
        seeds.append(prev)

    # Normalise all seeds (max = 1)
    out: List[np.ndarray] = []
    for s in seeds:
        s = np.clip(s, 0.0, 1000.0)
        mx = s.max()
        if mx > 0.0:
            s = s / mx
        else:
            s[:] = 1.0
        out.append(s.astype(np.float64))

    return out


# ----------------------------------------------------------------------
# Main optimisation routine
# ----------------------------------------------------------------------
def construct_function() -> List[float]:
    """
    Optimise a non‑negative step‑function that maximises the lower‑bound C.
    The routine respects a ≈950 s wall‑time budget, stores the best sequence
    in the global variable ``height_sequence_1`` and returns it.
    """
    start_time = time.time()
    TIME_LIMIT = 950.0                     # spare a few seconds for the host
    deadline = start_time + TIME_LIMIT

    # --------------------------------------------------------------
    # 0️⃣  Global seeding (high‑resolution)
    # --------------------------------------------------------------
    high_N = 2 ** 19                     # 524 288 points – good compromise
    fft_len = _next_pow2(2 * high_N - 1)

    print("[Info] Generating high‑resolution seeds …")
    seeds = _make_seeds(high_N)

    print(f"[Info] Evaluating {len(seeds)} seeds (fast surrogate) …")
    scored: List[Tuple[np.ndarray, float]] = []
    for i, s in enumerate(seeds):
        score = _compute_C(s)
        scored.append((s, score))
        if (i + 1) % 20 == 0 or i == len(seeds) - 1:
            print(f"[Seed] evaluated {i + 1}/{len(seeds)} — best so far {score:.6f}")

    scored.sort(key=lambda tup: tup[1], reverse=True)
    top_k = 5
    top_seeds = scored[:top_k]
    print(f"[Stage 0] best seed C≈{top_seeds[0][1]:.6f} (top‑{top_k})")

    # --------------------------------------------------------------
    # 1️⃣  Ascent – log‑C + curvature + flatness
    # --------------------------------------------------------------
    ascent_deadline = start_time + 0.55 * TIME_LIMIT   # 55 % of total time
    best_h = None
    best_score = -np.inf

    for idx, (seed_h, _) in enumerate(top_seeds):
        if time.time() >= ascent_deadline:
            break

        # start from log‑heights
        u0 = np.log(seed_h + 1e-12)

        # Phase A – strong curvature, strong flatness, aggressive LR
        phase_a_deadline = min(
            ascent_deadline,
            time.time() + (ascent_deadline - time.time()) * 0.40,
        )
        h_a, score_a = _ascent_logC_multi(
            u0,
            N=high_N,
            fft_len=fft_len,
            lr_start=0.8,
            lr_end=0.03,
            lambda_curv_start=0.7,
            lambda_curv_end=0.08,
            lambda_flat_start=1.0,
            lambda_flat_end=0.10,
            report_every=1500,
            deadline=phase_a_deadline,
            symmetric=False,
            noise_scale=0.07,
            noise_every=1000,
            grad_clip=7.0,
        )
        if score_a > best_score:
            best_score, best_h = score_a, h_a.copy()
            print(f"[Cand {idx+1}] Phase A best C≈{best_score:.6f}")

        # Phase B – milder penalties, finer learning‑rate
        phase_b_deadline = ascent_deadline
        h_b, score_b = _ascent_logC_multi(
            np.log(h_a + 1e-12),
            N=high_N,
            fft_len=fft_len,
            lr_start=0.18,
            lr_end=0.004,
            lambda_curv_start=0.08,
            lambda_curv_end=0.001,
            lambda_flat_start=0.12,
            lambda_flat_end=0.000,
            report_every=4000,
            deadline=phase_b_deadline,
            symmetric=False,
            noise_scale=0.0,
            noise_every=0,
            grad_clip=5.0,
        )
        if score_b > best_score:
            best_score, best_h = score_b, h_b.copy()
            print(f"[Cand {idx+1}] Phase B best C≈{best_score:.6f}")

    if best_h is None:
        raise RuntimeError("No candidate survived the ascent phase.")
    print(f"[Stage 1] after ascent C≈{best_score:.6f}")

    # --------------------------------------------------------------
    # 2️⃣  L‑BFGS‑B polishing (exact log C)
    # --------------------------------------------------------------
    polish_deadline = start_time + 0.80 * TIME_LIMIT
    if time.time() < polish_deadline:
        print("[Polish] L‑BFGS‑B start")
        h_pol, sc_pol = _polish_lbfgs(
            best_h,
            fft_len=fft_len,
            maxiter=30000,
            deadline=polish_deadline,
        )
        if sc_pol > best_score:
            best_score, best_h = sc_pol, h_pol.copy()
            print(f"[Polish] improved C≈{best_score:.6f}")

        # tiny random perturbation + second polish
        if time.time() < polish_deadline:
            pert = best_h + _rng.normal(scale=0.003, size=best_h.shape)
            pert = np.clip(pert, 0.0, 1000.0)
            mx = pert.max()
            if mx > 0.0:
                pert = pert / mx
            h_pol2, sc_pol2 = _polish_lbfgs(
                pert,
                fft_len=fft_len,
                maxiter=15000,
                deadline=polish_deadline,
            )
            if sc_pol2 > best_score:
                best_score, best_h = sc_pol2, h_pol2.copy()
                print(f"[Polish‑2] improved C≈{best_score:.6f}")

    # --------------------------------------------------------------
    # 3️⃣  Final simulated‑annealing walk
    # --------------------------------------------------------------
    if time.time() < deadline:
        print("[Anneal] final stochastic walk")
        h_final, final_sc = _annealing_hillclimb(best_h, deadline)
        if final_sc > best_score:
            best_score, best_h = final_sc, h_final.copy()
            print(f"[Anneal] final C≈{best_score:.6f}")

    # --------------------------------------------------------------
    # 4️⃣  Official evaluation & storage
    # --------------------------------------------------------------
    print("\n--- Final evaluation ------------------------------------------------")
    final_official = evaluate_sequence(best_h.tolist())
    print(f"Lower‑bound C (official) = {final_official:.6f}")
    print(f"Sequence length          = {len(best_h)}")

    globals()["height_sequence_1"] = best_h.tolist()
    return best_h.tolist()
```
