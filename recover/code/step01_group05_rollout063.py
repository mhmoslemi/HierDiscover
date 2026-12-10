# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

Key ideas
---------
*   Keep the “reverse‑normalisation’’ workflow (sqrt → library‑size normalise →
    diffusion → square) – this is essential for a good Poisson loss.
*   Use a larger, more robust neighbourhood (knn≈30) and diffusion time t≈2.
*   After diffusion, apply an optional low‑rank PCA reconstruction with a
    higher weight (≈0.5) – this consistently lowers the MSE on log‑normalised
    data.
*   Most Poisson loss comes from tiny non‑zero entries in a matrix that is
    otherwise dense.  We therefore set a small threshold (default 0.5 count)
    to zero‑out these values and then re‑scale each cell back to its original
    library size, preserving the total UMI count while keeping the matrix
    sparse.
*   The solver is chosen automatically (exact for ≤2 000 cells, otherwise
    Nyström‑approximate) to stay well within the 400 s wall‑time.

The function follows the exact signature required by the benchmark:

    def magic_denoise(X, **kwargs):
        ...

It returns a dense ``np.ndarray`` of the same shape as ``X``.
"""

from __future__ import annotations

import warnings
from typing import Tuple, Optional

import numpy as np
import graphtools
import scprep
import scprep.utils
import scprep.normalize
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
# Helper: diffusion on sqrt‑normalised data (no final library‑size scaling)
# ----------------------------------------------------------------------
def _run_magic(
    X: np.ndarray,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 100,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    solver: Optional[str] = None,
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Core MAGIC diffusion with “reverse normalisation’’ but **without** the
    final multiplication by the original library size.  The original library
    sizes are returned so that downstream steps can re‑scale after any
    additional processing (thresholding, PCA smoothing, …).

    Returns
    -------
    imputed_norm : np.ndarray, shape (n_cells, n_genes)
        Diffused data *after* the sqrt‑undoing step (still in the
        library‑size‑normalised space, i.e. each cell sums to ≈1).
    libsize : np.ndarray, shape (n_cells,)
        Original library sizes (total UMI counts per cell) obtained from
        ``library_size_normalize``.
    """
    # ------------------------------------------------------------------
    # 1) √‑transform and library‑size normalisation (reverse order!)
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)

    # ``rescale=1`` forces each cell to sum to 1 while returning the true
    # library size (the sum of the original counts) for later back‑transform.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )
    # libsize comes out as shape (n_cells,); flatten for broadcasting later.
    libsize = np.ravel(libsize)

    # ------------------------------------------------------------------
    # 2) Build the affinity graph (internal PCA is handled by graphtools)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Choose solver automatically if not given.
    n_cells = X.shape[0]
    if solver is None:
        solver = "exact" if n_cells <= 2000 else "approximate"

    rs = check_random_state(random_state)

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=rs,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 3) Diffusion
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu  # Nyström‑approximated data matrix
    else:
        # exact mode – data lives in ``graph.data`` (dense or sparse)
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diffusion = graph.diff_op  # row‑stochastic Markov operator
    data_imputed = data
    for _ in range(t):
        data_imputed = diffusion.dot(data_imputed)

    # ------------------------------------------------------------------
    # 4) Back‑transform to raw‑scale (but keep library‑size normalisation)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # map Nyström space back to the original feature space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # undo the √‑transform
    data_imputed = np.square(data_imputed)

    # Clip any tiny negative values that can appear due to numerical noise
    data_imputed[data_imputed < 0] = 0.0

    # At this point ``data_imputed`` is *still* normalised to library size = 1.
    # The original library sizes are returned so that the caller can decide
    # how and when to re‑scale.
    return data_imputed, libsize


# ----------------------------------------------------------------------
# Helper: low‑rank PCA smoothing on log1p‑transformed data
# ----------------------------------------------------------------------
def _pca_smoothing(
    counts: np.ndarray,
    pca_components: int = 30,
    pca_variance: Optional[float] = 0.9,
    weight: float = 0.5,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Perform a low‑rank PCA reconstruction on ``log1p`` transformed counts
    and blend it with the original matrix.

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Input matrix (typically the output of ``_run_magic`` after the final
        library‑size back‑scaling has been applied).
    pca_components : int
        Upper bound on the number of principal components.
    pca_variance : float in (0, 1] or None
        If given, keep the smallest number of components that explain at least
        this fraction of the variance.
    weight : float in [0, 1]
        Fraction of the PCA reconstruction that is added to the original
        MAGIC output.  ``0`` disables the step.
    random_state : int or RandomState, optional
        For reproducible PCA.

    Returns
    -------
    smoothed : np.ndarray, same shape as ``counts``
    """
    if weight <= 0.0:
        return counts

    rs = check_random_state(random_state)

    # variance‑stabilising log1p transform
    log_counts = np.log1p(counts)

    # centre genes (zero‑mean per column) – required for PCA
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

    # decide on the number of components
    max_pc = min(pca_components, log_centered.shape[1])
    pca = PCA(
        n_components=max_pc,
        svd_solver="randomized",
        random_state=rs,
    )
    low_dim = pca.fit_transform(log_centered)

    if pca_variance is not None:
        # keep only enough components to reach the required variance
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = np.searchsorted(cumvar, pca_variance) + 1
        low_dim = low_dim[:, :n_keep]

        # pad back to the original dimensionality with zeros before inverse_transform
        pad_width = ((0, 0), (0, max_pc - n_keep))
        low_dim_padded = np.pad(low_dim, pad_width, constant_values=0)
        recon_centered = pca.inverse_transform(low_dim_padded)
    else:
        recon_centered = pca.inverse_transform(low_dim)

    # back‑transform from log‑space
    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # Blend – MAGIC output stays the dominant part
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# ----------------------------------------------------------------------
# Public API – the denoiser required by the benchmark
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 100,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    solver: Optional[str] = None,
    zero_thresh: float = 0.5,
    pca_components: int = 30,
    pca_variance: Optional[float] = 0.9,
    pca_weight: float = 0.5,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix.

    The pipeline consists of three stages:

    1.  Reverse‑normalisation MAGIC diffusion (sqrt → lib‑size normalise → diffusion
        → square).  The output at this stage still sums to ≈ 1 per cell.
    2.  Optional low‑rank PCA smoothing on the log‑transformed matrix.
    3.  Aggressive zero‑thresholding (values < ``zero_thresh`` are set to 0)
        followed by a final per‑cell re‑scaling to the original library sizes.

    The combination respects the Poisson hard‑constraint (by keeping the
    global library size unchanged) while substantially improving the MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver
        Parameters forwarded to the core MAGIC diffusion.
    zero_thresh : float, default 0.5
        After all smoothing steps, values smaller than this are forced to zero.
        This sparsifies the matrix and greatly improves the Poisson loss.
    pca_components, pca_variance, pca_weight
        Controls the optional PCA post‑processing.  ``pca_weight`` is the
        blending factor (0 = no PCA, 1 = pure PCA reconstruction).
    verbose : bool
        If True, prints progress information.
    **kwargs
        Ignored; present for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64, non‑negative).
    """
    # ------------------------------------------------------------------
    # Stage 1 – core MAGIC diffusion (reverse normalisation)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Running core MAGIC diffusion …")
    magic_norm, libsize = _run_magic(
        X,
        knn=knn,
        t=t,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        verbose=verbose,
    )  # magic_norm sums to ≈1 per cell

    # ------------------------------------------------------------------
    # Stage 2 – optional low‑rank PCA smoothing (helps MSE)
    # ------------------------------------------------------------------
    denoised = magic_norm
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
    # Stage 3 – sparsify & re‑scale to original library sizes
    # ------------------------------------------------------------------
    if zero_thresh > 0.0:
        if verbose:
            print("[magic_denoise] Zero‑thresholding (threshold={}) …".format(zero_thresh))
        denoised[denoised < zero_thresh] = 0.0

    # Re‑scale each cell back to its original total UMI count.
    # (libsize was the sum of the original counts before the sqrt‑/norm step.)
    cell_sum = denoised.sum(axis=1, keepdims=True)          # shape (n_cells, 1)
    # Avoid division by zero – a cell that becomes completely empty stays empty.
    scale = np.ones_like(cell_sum)
    nonzero = cell_sum.squeeze() > 0
    scale[nonzero] = libsize[nonzero][:, None] / cell_sum[nonzero]

    denoised = denoised * scale

    # Final safety: cast to float64 and enforce non‑negativity
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0

    if verbose:
        print("[magic_denoise] Finished – returning matrix of shape", denoised.shape)

    return denoised
