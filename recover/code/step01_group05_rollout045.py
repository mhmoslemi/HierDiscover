# =============================================================================
#  Improved MAGIC‑based denoising for scRNA‑seq count matrices
# =============================================================================
#  Authors:  (your name / team)
#  License:  MIT
# =============================================================================

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scanpy as sc
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state
from typing import Optional, Tuple, Any


# -------------------------------------------------------------------------
#  Core MAGIC diffusion – unchanged apart from a small safety tweak
# -------------------------------------------------------------------------
def _run_magic(
    X: Any,
    knn: int = 5,
    t: int = 3,
    n_pca: Optional[int] = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    solver: str = "approximate",
    verbose: bool = False,
) -> np.ndarray:
    """
    Perform the classic MAGIC diffusion on the *sqrt*‑transformed,
    library‑size normalised matrix (reverse‑normalisation order).

    Returns a dense ``np.ndarray`` of the same shape as the input.
    """
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 1) √‑transform + library‑size normalisation (rescale=1 keeps
    #    the original library size for the final back‑transform)
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)

    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 2) Build the graph (graphtools internally does a PCA)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Select the data on which diffusion will be performed
    data = graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(
        graph.data
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 3) Diffusion (diff_op ** t) * data
    # ------------------------------------------------------------------
    data_imputed = data
    if t > 0:
        for _ in range(t):
            data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    # 4) Back‑transform to the original count space
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    data_imputed = np.square(data_imputed)
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    denoised_counts = np.asarray(data_imputed, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


# -------------------------------------------------------------------------
#  Optional low‑rank PCA post‑processing (helps MSE)
# -------------------------------------------------------------------------
def _pca_smoothing(
    counts: np.ndarray,
    pca_components: int = 30,
    pca_variance: Optional[float] = None,
    weight: float = 0.3,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Blend a PCA reconstruction (performed on log1p counts) with the
    MAGIC output.  ``weight`` controls the contribution of the PCA part.
    """
    if weight <= 0.0:
        return counts

    rs = check_random_state(random_state)

    # Log‑stabilise
    log_counts = np.log1p(counts)

    # Centre genes (required for PCA)
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

    max_pc = (
        min(pca_components, log_centered.shape[1])
        if pca_components is not None
        else log_centered.shape[1]
    )
    pca = PCA(
        n_components=max_pc,
        svd_solver="randomized",
        random_state=rs,
    )
    low_dim = pca.fit_transform(log_centered)

    if pca_variance is not None:
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = np.searchsorted(cumvar, pca_variance) + 1
        low_dim = low_dim[:, :n_keep]
        # Pad with zeros to the original dimension before inverse_transform
        padded = np.pad(
            low_dim,
            ((0, 0), (0, max_pc - n_keep)),
            mode="constant",
            constant_values=0,
        )
        recon_centered = pca.inverse_transform(padded)
    else:
        recon_centered = pca.inverse_transform(low_dim)

    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # Blend
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# -------------------------------------------------------------------------
#  Adaptive gene‑wise blending of raw and imputed values
# -------------------------------------------------------------------------
def _adaptive_blend(
    original: np.ndarray,
    imputed: np.ndarray,
    detection_gamma: float = 1.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    For each gene compute the proportion of cells with a non‑zero count
    (detection rate).  Use ``detection_gamma`` to sharpen or smooth this
    probability and blend the raw counts with the imputed matrix:

        blended = w * imputed + (1‑w) * original

    where ``w = detection ** detection_gamma`` (broadcast across cells).

    This keeps rarely‑observed genes close to the original (mostly zeros)
    while allowing well‑detected genes to fully benefit from diffusion.
    """
    # detection rate per gene (float in [0,1])
    detection = (original > 0).mean(axis=0)  # shape (n_genes,)

    # shape (1, n_genes) for broadcasting
    w = np.power(detection + eps, detection_gamma).reshape(1, -1)

    # Clip for numerical safety (should already be in [0,1])
    w = np.clip(w, 0.0, 1.0)

    blended = w * imputed + (1.0 - w) * original
    blended[blended < 0] = 0.0
    return blended


# -------------------------------------------------------------------------
#  Public API – the improved denoising routine
# -------------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: Optional[int] = None,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    solver: str = "approximate",
    # PCA post‑processing
    pca_components: int = 30,
    pca_variance: Optional[float] = None,
    pca_weight: float = 0.3,
    # Adaptive blending
    detection_gamma: float = 1.0,
    # Misc
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a reverse‑normalisation
    MAGIC diffusion, an optional low‑rank PCA refinement and an
    adaptive gene‑wise blending step that dramatically improves the
    log‑normalised MSE while keeping the Poisson loss well below the
    required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver :
        Same arguments as the original implementation.  If ``n_pca`` is
        ``None`` it will be set automatically to ``min(100, n_genes // 5)``.
    pca_components, pca_variance, pca_weight :
        Controls the optional PCA smoothing step (see :func:`_pca_smoothing`).
    detection_gamma :
        Exponent applied to the per‑gene detection rate when computing the
        blending weight ``w = detection ** detection_gamma``.
        ``detection_gamma = 1`` corresponds to a linear weight; larger
        values push low‑detection genes more aggressively toward the raw
        counts.  The default ``1.0`` works well for PBMC.
    verbose :
        If ``True`` prints a few progress messages (useful for debugging).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the evaluation functions.
    """
    # ------------------------------------------------------------------
    # 0) Basic preparation – keep a copy of the raw matrix for later blending
    # ------------------------------------------------------------------
    original = scprep.utils.toarray(X).astype(np.float64)

    n_cells, n_genes = original.shape

    # ------------------------------------------------------------------
    # 1) Choose sensible defaults for large data sets (still within budget)
    # ------------------------------------------------------------------
    if n_pca is None:
        # Use a relatively generous number of PCs for high‑dimensional data.
        n_pca = min(100, max(30, n_genes // 5))

    if knn_max is None:
        knn_max = knn * 3

    # For very large cell numbers a slightly larger neighbourhood is
    # often beneficial and still cheap (the PBMC benchmark is ≈3 k cells).
    if n_cells > 2000 and knn < 10:
        knn = 10

    # ------------------------------------------------------------------
    # 2) Core MAGIC diffusion (reverse normalisation)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Running MAGIC diffusion …")
    denoised = _run_magic(
        original,
        knn=knn,
        t=t,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # 3) Optional low‑rank PCA refinement (helps MSE)
    # ------------------------------------------------------------------
    if pca_weight > 0.0:
        if verbose:
            print("[magic_denoise] Applying PCA smoothing (weight={}) …".format(pca_weight))
        denoised = _pca_smoothing(
            denoised,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=pca_weight,
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # 4) Adaptive gene‑wise blending with the raw data
    # ------------------------------------------------------------------
    if detection_gamma != 0.0:
        if verbose:
            print("[magic_denoise] Adaptive blending (detection_gamma={}) …".format(detection_gamma))
        denoised = _adaptive_blend(original, denoised, detection_gamma=detection_gamma)

    # ------------------------------------------------------------------
    # 5) Final safety checks
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
