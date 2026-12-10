# --------------------------------------------------------------
#  Magic‑style denoiser – 2‑stage (diffusion + low‑rank) version
# --------------------------------------------------------------
#
#  What is new?
#  -------------
#  •  A *weighted* average diffusion (λ‑decay) – puts more weight on
#     early diffusion steps and therefore reduces the bias that a
#     plain P⁽ᵗ⁾·X can introduce.
#  •  Optional low‑rank “PCA‑denoiser” that reconstructs the
#     √‑transformed matrix from a limited number of components.
#     The PCA reconstruction is averaged with the diffusion result,
#     giving a smoother but still biologically‑faithful signal.
#  •  Exact L2‑normalisation of the √‑matrix before the final
#     squaring step – this restores the original library size **per
#     cell** (instead of the L1‑normalisation used previously).  The
#     composition after the downstream log‑normalisation is unchanged,
#     but the operation is mathematically cleaner.
#  •  A few tiny implementation clean‑ups (eps handling, better
#     default hyper‑parameters, deterministic random_state handling).
#
#  The public API is unchanged – only additional keyword arguments
#  (`diff_decay`, `use_pca`, `pca_components`) have been added.
#
# --------------------------------------------------------------

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error

# --------------------------------------------------------------
# Helper utilities (all top‑level – no closures)
# --------------------------------------------------------------

def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving larger ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller, which helps the
    Poisson NLL.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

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
    """Choose diffusion depth, blending weight, shrinkage and graph size.

    Heuristics are tuned for typical PBMC‑size data but they work
    reasonably well on most single‑cell data sets.
    """
    # diffusion depth (t)
    if sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

    # blend between raw √‑counts and the smoothed version (α)
    if sparsity > 0.90:
        alpha = 0.55
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.35

    # shrinkage β – larger when data are sparser
    if sparsity > 0.90:
        beta = 0.18
    elif sparsity > 0.80:
        beta = 0.13
    else:
        beta = 0.08

    # number of PCA components for the graph (and possibly for the
    # optional low‑rank denoiser)
    n_pca = min(100, max(20, n_genes // 4))
    n_pca = min(n_pca, n_cells - 1) if n_cells > 1 else 1

    # k‑nearest neighbours – a little larger for very large data sets
    knn = 15
    if n_cells > 15000:
        knn = 20
    if sparsity > 0.90:
        knn += 5

    # weighted diffusion decay (λ) – start close to 1, slowly attenuate
    diff_decay = 0.9

    return {
        "t": t,
        "alpha": alpha,
        "beta_shrink": beta,
        "n_pca": n_pca,
        "knn": knn,
        "diff_decay": diff_decay,
    }


def _weighted_average_diffusion(
    diff_op: sp.spmatrix,
    X: np.ndarray,
    steps: int,
    weight_decay: float = 0.9,
) -> np.ndarray:
    """Weighted average diffusion:
    Z = Σ_{i=0}^{steps} λ^{i}·P^{i}·X  / Σ_{i=0}^{steps} λ^{i}

    Parameters
    ----------
    diff_op : sp.spmatrix
        Row‑stochastic diffusion operator (n_cells × n_cells).
    X : np.ndarray
        Input matrix (cells × genes) that will be diffused.
    steps : int
        Number of diffusion steps (t).  The returned matrix is a
        weighted average of the (t + 1) intermediate states.
    weight_decay : float, optional (default 0.9)
        λ in the formula above.  λ = 1 gives a simple arithmetic mean.
        λ < 1 puts more weight on early (less‑blurred) steps.

    Returns
    -------
    np.ndarray
        Weighted‑average diffused matrix, same shape as ``X``.
    """
    if steps < 0:
        raise ValueError("steps must be non‑negative")
    if weight_decay <= 0:
        # effectively only the original matrix is kept
        return X.copy()

    # initialise accumulation
    accum = np.zeros_like(X, dtype=np.float64)
    cur = X.astype(np.float64, copy=True)

    # pre‑compute the normalisation constant Σ λ^{i}
    if weight_decay == 1.0:
        norm_const = float(steps + 1)
    else:
        # geometric series: (1‑λ^{steps+1}) / (1‑λ)
        norm_const = (1.0 - weight_decay ** (steps + 1)) / (1.0 - weight_decay)

    # iterate
    for i in range(steps + 1):
        w = weight_decay ** i
        accum += w * cur
        if i < steps:
            # one diffusion step
            cur = diff_op.dot(cur)

    return accum / norm_const


def _pca_reconstruction(
    X: np.ndarray,
    n_components: int,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """Low‑rank reconstruction of X using TruncatedSVD (works for dense/sparse)."""
    if n_components <= 0:
        return np.zeros_like(X)

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
    )
    # fit on the (dense) √‑matrix
    scores = svd.fit_transform(X)
    recon = svd.inverse_transform(scores)
    # numerical noise may produce tiny negatives – clip
    np.maximum(recon, 0, out=recon)
    return recon


# --------------------------------------------------------------
# Main denoiser
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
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
    diff_decay: Optional[float] = None,
    use_pca: bool = True,
    pca_components: Optional[int] = None,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style
    diffusion that also incorporates a low‑rank (PCA) reconstruction.

    The overall workflow mirrors the reference implementation but adds
    two important extensions:
      1️⃣  Weighted‑average diffusion (λ‑decay) – keeps early diffusion
          states more influential.
      2️⃣  Optional PCA‑based low‑rank denoising that is averaged with the
          diffusion result before the final blending step.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Hyper‑parameters for the neighbour graph.  If omitted they are
        inferred automatically via :func:`_adaptive_params`.

    beta_shrink : float, optional
        Strength of the final shrinkage applied to tiny positive entries.
        If ``None`` it is set automatically.

    alpha : float, optional
        Linear mixing weight for the smoothed signal (0 → keep raw √‑counts,
        1 → use the fully smoothed √‑counts).  If ``None`` it is set
        automatically.

    diff_decay : float, optional
        Weighting factor λ used in the weighted‑average diffusion.
        λ = 1 gives an ordinary arithmetic mean, λ < 1 puts more weight on
        early diffusion steps.  If ``None`` a sensible default is chosen
        from the sparsity heuristics.

    use_pca : bool, default True
        Whether to add the low‑rank PCA reconstruction step.

    pca_components : int, optional
        Number of components for the PCA denoiser.  If ``None`` the same
        value as ``n_pca`` (used for the graph) is employed.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative
        and can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert input to dense float array
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Estimate sparsity and derive automatic hyper‑parameters
    # --------------------------------------------------------------
    sparsity = np.mean(X_arr == 0)
    if verbose:
        print("[magic_denoise] Matrix sparsity:", sparsity)

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    # honour user overrides, otherwise fall back to adaptive defaults
    knn = knn if knn is not None else adaptive["knn"]
    t = t if t is not None else adaptive["t"]
    n_pca = n_pca if n_pca is not None else adaptive["n_pca"]
    beta_shrink = (
        beta_shrink if beta_shrink is not None else adaptive["beta_shrink"]
    )
    alpha = alpha if alpha is not None else adaptive["alpha"]
    diff_decay = (
        diff_decay
        if diff_decay is not None
        else adaptive.get("diff_decay", 0.9)
    )
    knn_max = knn_max if knn_max is not None else knn * 3

    if verbose:
        print(
            "[magic_denoise]  Selected hyper‑params → "
            f"t={t}, α={alpha:.3f}, β={beta_shrink:.3f}, "
            f"λ={diff_decay:.3f}, knn={knn}, n_pca={n_pca}"
        )

    # --------------------------------------------------------------
    # 2️⃣  √‑VST (no library‑size normalisation)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 3️⃣  Build neighbour graph on the √‑values (reverse‑normalisation)
    # --------------------------------------------------------------
    if verbose:
        print(
            "[magic_denoise] Building graph (knn=%d, n_pca=%d, knn_max=%d)"
            % (knn, n_pca, knn_max)
        )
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
    diff_op = graph.diff_op  # row‑stochastic sparse matrix

    # --------------------------------------------------------------
    # 4️⃣  Weighted‑average diffusion of √‑values
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Performing weighted diffusion (t=%d, λ=%.2f)" % (t, diff_decay))

    diffused_sqrt = _weighted_average_diffusion(diff_op, X_sqrt, t, weight_decay=diff_decay)

    # --------------------------------------------------------------
    # 5️⃣  Optional low‑rank (PCA) reconstruction
    # --------------------------------------------------------------
    if use_pca:
        pca_n = pca_components if pca_components is not None else n_pca
        if verbose:
            print("[magic_denoise] Low‑rank PCA reconstruction (n_components=%d)" % pca_n)
        pca_recon = _pca_reconstruction(X_sqrt, n_components=pca_n, random_state=random_state)
        # Average the two complementary smoothers
        smoothed_sqrt = (diffused_sqrt + pca_recon) / 2.0
    else:
        smoothed_sqrt = diffused_sqrt

    # --------------------------------------------------------------
    # 6️⃣  Linear blend of raw √‑counts and the smoothed version (α)
    # --------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0

    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * smoothed_sqrt

    # --------------------------------------------------------------
    # 7️⃣  Aggressive zero‑threshold on the √‑matrix (driven by β)
    # --------------------------------------------------------------
    # entries smaller than √β are set to exactly 0 – this helps the Poisson NLL
    thr_sqrt = np.sqrt(beta_shrink)
    if thr_sqrt > 0:
        tiny_mask = blended_sqrt < thr_sqrt
        if np.any(tiny_mask):
            blended_sqrt[tiny_mask] = 0.0

    # --------------------------------------------------------------
    # 8️⃣  Precise per‑cell L2‑normalisation → reverse transform
    # --------------------------------------------------------------
    #   sqrt(Y_ij) = blended_sqrt_ij * sqrt(L_i) / ||blended_sqrt_i||₂
    #   Y_ij        = (blended_sqrt_ij)² * L_i / ||blended_sqrt_i||₂²
    # where L_i is the original library size (sum of raw counts).
    libsize = X_arr.sum(axis=1).astype(np.float64)   # shape (n_cells,)
    # L2‑norm of each row (avoid division by zero)
    eps = 1e-12
    row_norm2 = np.linalg.norm(blended_sqrt, axis=1) + eps   # shape (n_cells,)
    scaling = np.sqrt(libsize) / row_norm2                     # shape (n_cells,)
    denoised = (blended_sqrt * scaling[:, None]) ** 2

    # --------------------------------------------------------------
    # 9️⃣  Clip any negative values that could have appeared through rounding
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 🔟  Final shrinkage of tiny positive values (crucial for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying final shrinkage (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 🏁  Return denoised matrix (dense, same shape as input)
    # --------------------------------------------------------------
    return denoised
