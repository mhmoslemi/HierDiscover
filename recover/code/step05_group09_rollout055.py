# --------------------------------------------------------------
#  Enhanced reverse‑normalisation MAGIC denoiser (MSE‑optimised)
# --------------------------------------------------------------
#  • Standardises the √‑VST before graph construction (better neighbours)
#  • Keeps original cell library sizes after diffusion (reduces bias)
#  • Adaptive hyper‑parameters tuned to sparsity
#  • Optional stronger pruning of tiny values (β‑shrink)
#  • Gene‑wise column scaling with a wider admissible range
# --------------------------------------------------------------

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional

import numpy as np
import scprep
import graphtools
from scipy import sparse

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress tiny positive entries with the function

        x → x² / (x + β)   (β > 0)

    This heavily penalises values that are close to zero, which improves the
    Poisson‑negative‑log‑likelihood while having a modest impact on the MSE.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int) -> Dict[str, Any]:
    """
    Choose defaults for the most important hyper‑parameters based on matrix
    sparsity.  The values are intentionally a bit more conservative (smaller
    diffusion depth `t` and blending weight `α`) than the original reference
    implementation – this reduces over‑smoothing and therefore the MSE.
    """
    # diffusion depth (t)
    if sparsity > 0.93:
        t = 4
    elif sparsity > 0.90:
        t = 3
    elif sparsity > 0.80:
        t = 2
    else:
        t = 2

    # blending weight α  (0 → raw √, 1 → fully diffused √)
    if sparsity > 0.93:
        alpha = 0.55
    elif sparsity > 0.90:
        alpha = 0.45
    elif sparsity > 0.80:
        alpha = 0.35
    else:
        alpha = 0.30

    # shrinkage β – stronger when data are sparser
    if sparsity > 0.93:
        beta_shrink = 0.18
    elif sparsity > 0.90:
        beta_shrink = 0.13
    elif sparsity > 0.80:
        beta_shrink = 0.09
    else:
        beta_shrink = 0.07

    # number of PCA components – cap at a sensible ceiling
    n_pca = min(80, max(30, n_genes // 5))

    # neighbour‑graph size
    knn = 15
    if n_cells > 15000:
        knn = 20

    return {
        "t": t,
        "alpha": alpha,
        "beta_shrink": beta_shrink,
        "n_pca": n_pca,
        "knn": knn,
    }


def _scale_columns_to_match(
    Y: np.ndarray,
    X_ref: np.ndarray,
    target_sum: float = 10000.0,
    max_scale: float = 3.0,
    min_scale: float = 0.33,
) -> np.ndarray:
    """
    Column‑wise scaling so that the **library‑size normalised** gene‑wise
    means of ``Y`` match those of the reference matrix ``X_ref`` (the raw
    counts).  The scaling factors are clipped to ``[min_scale, max_scale]`` to
    avoid pathological distortions.
    """
    # Reference – raw counts, normalised to target_sum per cell
    lib_ref = X_ref.sum(axis=1)
    lib_ref[lib_ref == 0] = 1.0  # safety against empty cells
    ref_norm = X_ref / lib_ref[:, None] * target_sum
    ref_gene_mean = ref_norm.mean(axis=0)

    # Denoised matrix Y
    lib_y = Y.sum(axis=1)
    lib_y[lib_y == 0] = 1.0
    y_norm = Y / lib_y[:, None] * target_sum
    y_gene_mean = y_norm.mean(axis=0)

    eps = 1e-12
    scale = ref_gene_mean / (y_gene_mean + eps)
    scale = np.clip(scale, min_scale, max_scale)
    return Y * scale


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------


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
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion while
    preserving per‑cell library sizes and using a variance‑stabilising sqrt
    transform that is standardised before the graph is constructed.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs,
    beta_shrink, alpha : optional
        Hyper‑parameters – if omitted they are chosen automatically from the
        matrix sparsity.
    verbose : bool, default=False
        Print progress information.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix – same shape as ``X``.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense float matrix (no copy if already dense)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Library sizes (original) – keep for later scaling
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)
    # Cells with zero UMIs are set to 1.0 to avoid division by zero later;
    # they will remain all‑zero after the whole pipeline.
    libsize[libsize == 0] = 1.0

    # --------------------------------------------------------------
    # 2️⃣  Sparsity‑driven automatic hyper‑parameter selection
    # --------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Matrix sparsity:", sparsity)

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

    # --------------------------------------------------------------
    # 3️⃣  √‑VST (no library‑size normalisation)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)  # variance stabilising transform

    # --------------------------------------------------------------
    # 4️⃣  Standardise √‑values for graph construction
    # --------------------------------------------------------------
    gene_means = X_sqrt.mean(axis=0)
    gene_stds = X_sqrt.std(axis=0, ddof=0) + 1e-12
    X_std = (X_sqrt - gene_means) / gene_stds

    # --------------------------------------------------------------
    # 5️⃣  Build neighbour graph on the standardised √‑values
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building graph: knn=%d, n_pca=%d, knn_max=%d" %
              (knn, n_pca, knn_max))

    graph = graphtools.Graph(
        X_std,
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

    # --------------------------------------------------------------
    # 6️⃣  Diffuse the **raw** √‑values t times
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing (t=%d) …" % t)

    data = X_sqrt if solver == "exact" else graph.data_nu
    for _ in range(t):
        data = diff_op.dot(data)   # diffusion step
    diffused_sqrt = data if solver == "exact" else graph.inverse_transform(data)

    # --------------------------------------------------------------
    # 7️⃣  Optional pruning of extremely small diffused √‑values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        thr = np.sqrt(beta_shrink)
        mask = diffused_sqrt < thr
        if np.any(mask):
            diffused_sqrt[mask] = 0.0

    # --------------------------------------------------------------
    # 8️⃣  Linear blend of raw and diffused √‑values (controlled by α)
    # --------------------------------------------------------------
    alpha = float(alpha)
    alpha = np.clip(alpha, 0.0, 1.0)
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 9️⃣  Preserve original library size:
    #     For each cell i we compute a scaling factor
    #     s_i = L_i / Σ_g (blended_sqrt[i,g]²)
    #     and set   X̂_i,g = (blended_sqrt[i,g]²) * s_i .
    # --------------------------------------------------------------
    row_sq_sum = np.square(blended_sqrt).sum(axis=1)            # shape (n_cells,)
    eps = 1e-12
    scaling_factor = libsize / (row_sq_sum + eps)               # shape (n_cells,)
    # No hard clipping here – the original MAGIC also allows very large factors.
    denoised = np.square(blended_sqrt) * scaling_factor[:, None]

    # --------------------------------------------------------------
    # 1️⃣0️⃣  Gene‑wise column scaling to match reference means
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Column‑wise scaling to match raw gene means")
    denoised = _scale_columns_to_match(
        denoised,
        X_arr,
        target_sum=10000.0,
        max_scale=3.0,
        min_scale=0.33,
    )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Shrink very small positive values (helps Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying β‑shrink (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Final safeguard: non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – denoised shape:", denoised.shape)

    return denoised
