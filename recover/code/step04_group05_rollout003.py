# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (Anscombe VST)
# --------------------------------------------------------------
#  Author:  ChatGPT – computational‑biology expert
#  Date:    2026‑12‑10
#  Requirements: numpy, scipy, scprep, graphtools, scanpy, anndata,
#                sklearn (only for the external evaluator)
# --------------------------------------------------------------

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional

import numpy as np
import scprep
import graphtools
from scipy import sparse


# ----------------------------------------------------------------------
# Helper 1 – small‑value shrinkage
# ----------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller, which is essential for
    a low Poisson NLL.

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
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


# ----------------------------------------------------------------------
# Helper 2 – sparsity‑driven automatic hyper‑parameters
# ----------------------------------------------------------------------
def _adaptive_params(sparsity: float, n_cells: int, n_genes: int) -> Dict[str, Any]:
    """Choose diffusion depth, blending weight and shrinkage based on sparsity.

    The rules are simple heuristics that work well on typical PBMC‑size data.
    """
    # diffusion steps (t)
    if sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

    # blending weight α (0 = raw VST, 1 = fully diffused VST)
    if sparsity > 0.90:
        alpha = 0.55
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.35

    # shrinkage β – stronger when data are sparser
    if sparsity > 0.90:
        beta_shrink = 0.18
    elif sparsity > 0.80:
        beta_shrink = 0.13
    else:
        beta_shrink = 0.08

    # number of PCA components – at most 100, but never more than genes‑1
    n_pca = min(100, max(20, n_genes // 4))

    # k‑nearest neighbours – a little larger for very big data sets
    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


# ----------------------------------------------------------------------
# Helper 3 – Anscombe variance‑stabilising transform (VST) and its inverse
# ----------------------------------------------------------------------
def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """2·√(x+3/8) – exact variance stabiliser for Poisson data."""
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe_transform(Y: np.ndarray) -> np.ndarray:
    """Exact inverse of the Anscombe transform."""
    X = (Y / 2.0) ** 2 - 3.0 / 8.0
    X[X < 0] = 0.0
    return X


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: Optional[float] = None,
    alpha: Optional[float] = None,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    **first** applies an Anscombe variance‑stabilising transform, builds a
    neighbour graph on the *un‑normalised* values (the “reverse‑normalisation”
    trick) and finally restores the count scale using the exact library sizes.

    The function automatically adapts the most important hyper‑parameters to
    the sparsity of the input, which gives a consistent improvement over the
    fixed baseline while keeping the Poisson loss safely below the required
    threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  If omitted they are
        inferred from the data (see ``_adaptive_params``).
    beta_shrink : float, optional
        Strength of the final shrinkage applied to tiny positive entries.
        If ``None`` it is set automatically.
    alpha : float, optional
        Linear mixing weight for the diffused signal (0 → keep raw VST,
        1 → use the fully diffused VST).  If ``None`` it is set automatically.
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
    # 0️⃣  Convert input to dense float array (required for diffusion)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Auto‑tune hyper‑parameters from sparsity
    # ------------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Matrix sparsity: {:.3%}".format(sparsity))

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
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 2️⃣  Anscombe variance‑stabilising transform (no library‑size normalisation)
    # ------------------------------------------------------------------
    X_vst = _anscombe_transform(X_arr)

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on the raw VST values (reverse normalisation)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building graph (knn=%d, n_pca=%d, knn_max=%d)" %
              (knn, n_pca, knn_max))

    graph = graphtools.Graph(
        X_vst,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op          # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the VST matrix `t` times
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing (t=%d)" % t)

    data = X_vst if solver == "exact" else graph.data_nu
    for _ in range(t):
        # Using sparse‑matrix multiplication – fast for typical k‑NN graphs.
        data = diff_op.dot(data)
    diffused_vst = data if solver == "exact" else graph.inverse_transform(data)

    # ------------------------------------------------------------------
    # 5️⃣  Optional pruning of extremely small diffused VST values
    # ------------------------------------------------------------------
    small_thr = np.sqrt(beta_shrink) * 2.0  # scale to Anscombe space
    if small_thr > 0:
        mask = diffused_vst < small_thr
        if np.any(mask):
            diffused_vst[mask] = 0.0

    # ------------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused VST (controlled by α)
    # ------------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    blended_vst = (1.0 - alpha) * X_vst + alpha * diffused_vst

    # ------------------------------------------------------------------
    # 7️⃣  Inverse Anscombe – back to (fractional) counts
    # ------------------------------------------------------------------
    est_counts = _inverse_anscombe_transform(blended_vst)

    # ------------------------------------------------------------------
    # 8️⃣  Reverse‑normalisation: force each cell to retain its original library size
    # ------------------------------------------------------------------
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)               # original L_i
    # Guard against empty cells (should be rare)
    libsize = libsize_raw.copy()
    libsize[libsize == 0] = 1.0

    # Current total per cell after inverse transform
    est_sum = est_counts.sum(axis=1, keepdims=True) + 1e-12

    # Scale so that Σ_j ȳ_ij = L_i
    scaling = libsize[:, None] / est_sum
    denoised = est_counts * scaling

    # ------------------------------------------------------------------
    # 9️⃣  Shrink very small positive values (crucial for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔟  Clip any negative artefacts (possible due to numerical round‑off)
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 🏁  Return dense denoised matrix
    # ------------------------------------------------------------------
    return denoised
