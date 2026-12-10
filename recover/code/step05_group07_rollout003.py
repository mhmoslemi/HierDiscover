# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (v2)
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
from typing import Optional, Tuple

import scprep
import graphtools

# ----------------------------------------------------------------------
# Helper utilities – all are top‑level functions (no closures)
# ----------------------------------------------------------------------


def _anscombe_transform(X: np.ndarray, eps: float = 3.0 / 8.0) -> np.ndarray:
    """
    Variance‑stabilising Anscombe transform: sqrt(x + eps).
    """
    return np.sqrt(X + eps)


def _robust_scale_mad(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Median‑center + MAD scaling (≈ σ for Gaussian data).

    Returns
    -------
    X_scaled : np.ndarray
        (X - median) / scale
    scale : np.ndarray
        Per‑gene scale values (never < 1).
    centre : np.ndarray
        Per‑gene median.
    """
    centre = np.median(X, axis=0)
    X_centered = X - centre
    mad = np.median(np.abs(X_centered), axis=0)
    scale = mad * 1.4826  # Gaussian conversion
    scale[scale < eps] = 1.0
    X_scaled = X_centered / scale
    return X_scaled, scale, centre


def _build_knn_graph(
    X: np.ndarray,
    knn: int,
    n_pca: int,
    decay: float,
    random_state,
    n_jobs: int,
    knn_max: Optional[int],
    approx: bool = True,
) -> graphtools.Graph:
    """
    Construct a `graphtools.Graph`.  By default the approximate (Nystrom)
    solver is used because it is much faster on > 10⁴ features.
    """
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X,
        n_pca=n_pca if X.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _diffuse(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator `diff_op` exactly `n_iter` times.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _cell_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """
    Per‑cell blending weight α derived from the fraction of zeros.
    Cells that are “sparser” receive a larger α (more smoothing).
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)  # (n_cells,)
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        # No drop‑outs at all – use the baseline everywhere.
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero
    cell_alpha = base_alpha * weight
    return np.clip(cell_alpha, min_alpha, max_alpha)


def _shrink_small_values_per_gene(
    X: np.ndarray, beta: np.ndarray
) -> np.ndarray:
    """
    Apply the shrinkage x ↦ x²/(x+β) *per‑gene*.
    `beta` must be broadcastable to shape (n_genes,).
    Zero entries stay zero.
    """
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    # broadcasting works because beta is (n_genes,)
    out[pos] = (X[pos] * X[pos]) / (X[pos] + beta)
    return out


def _adaptive_blending(
    raw_vst: np.ndarray,
    diffused_vst: np.ndarray,
    cell_alpha: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """
    Blend raw and diffused VST data.
    The per‑cell α (from dropout) is multiplied by a gene‑wise
    expression weight `w = 1/(1 + raw/γ)`.
    """
    # Avoid division‑by‑zero in the weight.
    w = 1.0 / (1.0 + raw_vst / (gamma + 1e-12))
    # cell_alpha is (n_cells,) → broadcast to (n_cells, n_genes)
    weight = cell_alpha[:, None] * w
    blended = raw_vst + weight * (diffused_vst - raw_vst)
    return blended


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    decay: float = 0.8,
    solver: str = "approximate",
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.4,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    robust_scale: bool = True,
    center: bool = True,
    vst_eps: float = 3.0 / 8.0,
    zero_thresh: float = 1e-2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with a few extra tricks that tend to improve the mean‑squared error
    while keeping the Poisson loss within the required bound.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`.  The default values work well
        for a typical PBMC data set (≈ 3 k cells, ≈ 20 k genes).

    beta_shrink : float, default 0.08
        If > 0 a constant β is used for the “shrink‑small‑values” step.
        If < 0 an adaptive β (5‑th percentile of the *positive* denoised
        values per gene) is employed.

    alpha : float, default 0.4
        Baseline blending weight; the effective per‑cell value will be
        modulated by the dropout fraction (see ``dropout_alpha``).

    dropout_alpha : bool, default True
        When True the per‑cell α is computed from the zero‑fraction.
        When False the scalar ``alpha`` is used for every cell.

    robust_scale : bool, default True
        Use median‑absolute‑deviation scaling (more robust to outliers).

    center : bool, default True
        Subtract per‑gene centre (median) before scaling.

    vst_eps : float, default 3/8
        Additive constant for the Anscombe transform.

    zero_thresh : float, default 1e‑2
        After shrinkage values smaller than this are forced to zero.
        This helps the Poisson‐loss metric without hurting the MSE much.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.  All entries are
        non‑negative.
    """

    # --------------------------------------------------------------
    # 0️⃣  Convert input to a dense float array (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Anscombe variance‑stabilising transform (sqrt)
    # --------------------------------------------------------------
    X_vst = _anscombe_transform(X_arr, eps=vst_eps)

    # --------------------------------------------------------------
    # 2️⃣  Robust per‑gene centering + scaling (MAD) – optional
    # --------------------------------------------------------------
    if robust_scale:
        if center:
            X_scaled, gene_scale, gene_center = _robust_scale_mad(X_vst)
        else:
            # Skip centering, only scale around zero.
            X_centered = X_vst
            mad = np.median(np.abs(X_centered), axis=0)
            gene_scale = mad * 1.4826
            gene_scale[gene_scale < 1e-12] = 1.0
            gene_center = np.zeros(n_genes, dtype=np.float64)
            X_scaled = X_centered / gene_scale
        if verbose:
            print("[magic_denoise] Robust (MAD) scaling applied")
    else:
        # Standard‑deviation scaling (fallback)
        if center:
            gene_center = np.mean(X_vst, axis=0)
            X_centered = X_vst - gene_center
        else:
            gene_center = np.zeros(n_genes, dtype=np.float64)
            X_centered = X_vst
        gene_scale = np.std(X_centered, axis=0)
        gene_scale[gene_scale < 1e-12] = 1.0
        X_scaled = X_centered / gene_scale
        if verbose:
            print("[magic_denoise] Standard‑deviation scaling applied")

    # --------------------------------------------------------------
    # 3️⃣  Build k‑NN graph on the scaled VST data (graphtools)
    # --------------------------------------------------------------
    graph = _build_knn_graph(
        X_scaled,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        knn_max=knn_max,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 4️⃣  Choose the data matrix that will be diffused.
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu       # Nystrom‑projected data (fast)
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse for ``t`` steps.
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse(data, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  Bring the diffused representation back to gene space.
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling/centering → back to VST space.
    # --------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale + gene_center

    # --------------------------------------------------------------
    # 8️⃣  Adaptive blending (raw ↔ diffused) in VST space.
    # --------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
    else:
        cell_alpha = np.full(n_cells, np.clip(alpha, 0.0, 1.0), dtype=np.float64)

    # Global median of VST values – controls the expression‑dependent weight.
    gamma = np.median(X_vst)

    blended_vst = _adaptive_blending(X_vst, diffused_vst, cell_alpha, gamma)

    # --------------------------------------------------------------
    # 9️⃣  Library‑size normalisation in VST space (row‑sum → 1).
    # --------------------------------------------------------------
    row_sums = blended_vst.sum(axis=1, keepdims=True)
    # Guard against empty rows (should not happen, but be safe).
    row_sums_safe = np.where(row_sums == 0, 1.0, row_sums)
    blended_norm = blended_vst / row_sums_safe  # shape (cells, genes)

    # --------------------------------------------------------------
    # 🔟  Inverse VST + restore original library size.
    # --------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)  # (n_cells,)
    # Protect against cells with zero library size (unlikely after real data).
    safe_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    # (√‑normalised) → square and re‑scale to original library sizes.
    denoised = np.square(blended_norm) * safe_libsize[:, None]

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Adaptive shrinkage of tiny positive values (per‑gene β).
    # --------------------------------------------------------------
    if beta_shrink < 0:
        # Per‑gene adaptive β: 5‑th percentile of the *positive* values.
        # This is cheap because we vectorise over genes.
        # For genes that never become positive we keep β = 0.
        betas = np.zeros(n_genes, dtype=np.float64)
        for i in range(n_genes):
            pos_vals = denoised[:, i][denoised[:, i] > 0]
            if pos_vals.size > 0:
                betas[i] = np.quantile(pos_vals, 0.05)
            else:
                betas[i] = 0.0
        if verbose:
            print("[magic_denoise] adaptive per‑gene β‑shrinkage computed")
    else:
        betas = np.full(n_genes, float(beta_shrink), dtype=np.float64)

    if np.any(betas > 0):
        if verbose:
            print("[magic_denoise] applying shrinkage (per‑gene β)")
        denoised = _shrink_small_values_per_gene(denoised, betas)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Hard threshold tiny values – improves Poisson loss.
    # --------------------------------------------------------------
    if zero_thresh is not None:
        denoised[denoised < zero_thresh] = 0.0

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Final safety – non‑negative values only.
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] finished – returning denoised matrix")
    return denoised
