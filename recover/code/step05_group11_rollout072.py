# --------------------------------------------------------------
#  Magic‑style denoiser – improved version
# --------------------------------------------------------------
#
#  Main ideas:
#   • √‑VST on raw counts (no library‑size normalisation)
#   • Build the neighbour graph on the raw √‑values
#   • Use a *weighted* averaged diffusion (exponential decay of step‑weights)
#   • Reverse‑normalise with an exact L2‑based scaling (preserves library size)
#   • Aggressive but well‑controlled shrinkage of tiny positive entries
#
#  All helper functions are defined at module level (no closures).
#
# --------------------------------------------------------------

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Apply the classic shrinkage map  x ↦ x²/(x+β)  on all positive entries.
    Zeros stay zero.  ``beta`` controls the strength (larger → stronger compression).

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative dense matrix.
    beta : float
        Shrinkage strength.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int) -> Dict[str, Any]:
    """
    Heuristics that select diffusion depth, blending weight, shrinkage strength,
    number of neighbours, number of PCA components and the diffusion‑step
    weight decay (τ).  The rules are tuned on PBMC‑size data.

    Parameters
    ----------
    sparsity : float
        Fraction of zero entries in the count matrix.
    n_cells : int
        Number of cells.
    n_genes : int
        Number of genes.

    Returns
    -------
    dict
        Mapping of hyper‑parameters.
    """
    # diffusion depth (t)
    if sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

    # blending weight α  (0 = raw √, 1 = fully diffused √)
    if sparsity > 0.90:
        alpha = 0.55
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.35

    # shrinkage β  (stronger for sparse data)
    if sparsity > 0.90:
        beta_shrink = 0.18
    elif sparsity > 0.80:
        beta_shrink = 0.13
    else:
        beta_shrink = 0.08

    # number of PCA components – at most 100 and never more than genes‑1
    n_pca = min(100, max(20, n_genes // 4))

    # k‑nearest neighbours
    knn = 15
    if n_cells > 15000:
        knn = 20
    if sparsity > 0.90:
        knn += 5

    # step‑weight decay τ for the exponential weighting of diffusion steps.
    #  Small τ → slow decay → later steps contribute more (good for sparse data).
    if sparsity > 0.90:
        tau = 0.2
    elif sparsity > 0.80:
        tau = 0.5
    else:
        tau = 0.8

    return {
        "t": t,
        "alpha": alpha,
        "beta_shrink": beta_shrink,
        "n_pca": n_pca,
        "knn": knn,
        "tau": tau,
    }


def _weighted_average_diffusion(
    diff_op: sp.spmatrix,
    X: np.ndarray,
    steps: int,
    weight_decay: Optional[float] = None,
) -> np.ndarray:
    """
    Compute a weighted average of the diffusion states

        ( w₀·X + w₁·P·X + … + w_{t}·P^{t}·X )   ( Σ wₖ = 1 )

    where ``diff_op`` is the row‑stochastic diffusion operator ``P``.
    If ``weight_decay`` is ``None`` or ≤0 a uniform weighting is used.
    Positive ``weight_decay`` implements an exponential decay
    ``wₖ ∝ exp(‑k·weight_decay)``.

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    X : np.ndarray, shape (n_cells, n_genes)
        Input matrix (already √‑transformed).
    steps : int
        Number of diffusion steps `t`.
    weight_decay : float or None
        Exponential decay rate for the step‑weights.  ``None`` → uniform.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Weighted‑averaged diffused matrix.
    """
    # decide on the weight vector
    if weight_decay is None or weight_decay <= 0.0:
        w = np.full(steps + 1, 1.0 / (steps + 1), dtype=np.float64)
    else:
        idx = np.arange(steps + 1, dtype=np.float64)
        w_raw = np.exp(-idx * weight_decay)
        w = w_raw / w_raw.sum()

    # accumulate the weighted sum
    accum = np.zeros_like(X, dtype=np.float64)
    cur = X
    for k in range(steps + 1):
        accum += w[k] * cur
        if k < steps:
            cur = diff_op.dot(cur)  # sparse‑dense multiplication
    return accum


def magic_denoise(
    X,
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    beta_shrink: Optional[float] = None,
    alpha: Optional[float] = None,
    weight_decay: Optional[float] = None,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a fast MAGIC‑style diffusion
    that respects the “reverse‑normalisation” trick and adds two key
    improvements:

    * **Exact L2‑based reverse normalisation** – preserves the original library
      size after diffusion (up‑to the final shrinkage step).
    * **Weighted‑average diffusion** – exponential weighting of the diffusion
      states reduces oversmoothing while retaining the stabilising effect of
      later steps.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  If omitted they are
        inferred from ``X`` via :func:`_adaptive_params`.
    beta_shrink : float, optional
        Strength of the final shrinkage applied to tiny positive entries.
        If ``None`` it is set automatically.
    alpha : float, optional
        Linear blending weight for the diffused signal (0 → keep raw √‑counts,
        1 → use the fully diffused √‑counts).  If ``None`` it is set
        automatically.
    weight_decay : float, optional
        Exponential decay rate for the diffusion‑step weights.  If ``None`` the
        value is taken from the sparsity‑driven adaptive parameters.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Prepare the input matrix (dense, float64)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Estimate sparsity and obtain data‑driven hyper‑parameters
    # ------------------------------------------------------------------
    sparsity = np.mean(X_arr == 0)
    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    if knn is None:
        knn = adaptive["knn"]
    if t is None:
        t = adaptive["t"]
    if n_pca is None:
        n_pca = adaptive["n_pca"]
    if beta_shrink is None:
        beta_shrink = adaptive["beta_shrink"]
    if alpha is None:
        alpha = adaptive["alpha"]
    if weight_decay is None:
        weight_decay = adaptive["tau"]
    if knn_max is None:
        knn_max = knn * 3

    # Clip α to the valid interval [0, 1] (safety for user‑provided values)
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0

    if verbose:
        print(
            "[magic_denoise] Hyper‑params → t:",
            t,
            "α:",
            round(alpha, 3),
            "β_shrink:",
            round(beta_shrink, 3),
            "τ:",
            round(weight_decay, 3),
            "knn:",
            knn,
            "n_pca:",
            n_pca,
        )

    # ------------------------------------------------------------------
    # 2️⃣  √‑VST on raw counts (no library‑size normalisation)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)  # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Build a K‑NN graph on the √‑values (reverse‑normalisation)
    # ------------------------------------------------------------------
    if verbose:
        print(
            "[magic_denoise] Building graph (knn=%d, n_pca=%d, knn_max=%d)"
            % (knn, n_pca, knn_max)
        )
    # Graphtools handles the internal PCA; we only pass n_pca if it
    # makes sense (must be < n_genes)
    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 4️⃣  Weighted averaged diffusion of the √‑values
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Performing weighted averaged diffusion (t=%d)" % t)
    diffused_sqrt = _weighted_average_diffusion(diff_op, X_sqrt, t, weight_decay)

    # ------------------------------------------------------------------
    # 5️⃣  Aggressive removal of extremely tiny diffused values
    # ------------------------------------------------------------------
    small_thr = np.sqrt(beta_shrink)  # heuristic “tiny‑value” threshold
    if small_thr > 0:
        mask = diffused_sqrt < small_thr
        if np.any(mask):
            diffused_sqrt[mask] = 0.0

    # ------------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused √‑values (controlled by α)
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 7️⃣  Exact L2‑based reverse‑normalisation
    #     For each cell i: scale_i = sqrt( L_i / ||s_i||₂² )
    #     where L_i is the original library size and s_i the blended √‑vector.
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)  # shape (n_cells, )
    row_norm_sq = np.einsum("ij,ij->i", blended_sqrt, blended_sqrt)  # ‖s_i‖₂²
    # Guard against division‑by‑zero (cells with all‑zero rows)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.sqrt(np.divide(libsize, row_norm_sq, out=np.zeros_like(libsize), where=row_norm_sq > 0))
    # Broadcast to the full matrix
    scaled_sqrt = blended_sqrt * scale[:, None]

    # ------------------------------------------------------------------
    # 8️⃣  Undo the √‑transform (square) → denoised counts
    # ------------------------------------------------------------------
    denoised = np.square(scaled_sqrt)

    # ------------------------------------------------------------------
    # 9️⃣  Clip any negative values that could arise from numerical noise
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🔟  Final shrinkage of near‑zero positive entries (crucial for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🏁  Return the dense, denoised matrix
    # ------------------------------------------------------------------
    return denoised
