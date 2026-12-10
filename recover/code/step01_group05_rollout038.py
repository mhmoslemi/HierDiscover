# -*- coding: utf-8 -*-
"""
Improved MAGIC‑based denoising for scRNA‑seq count matrices.

The function `magic_denoise` has the same public signature as the reference
implementation but uses smarter defaults and an optional blend with the raw
counts.  All helper functions are defined at module level so that they can be
imported independently if required.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
# Core MAGIC diffusion (identical to the reference implementation, with a
# small safety guard around `knn_max`).
# ----------------------------------------------------------------------
def _run_magic(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 1,
    solver: str = "approximate",
    verbose: bool = False,
):
    """
    Perform the classic MAGIC diffusion step with *reverse* library‑size
    normalisation (sqrt → normalise → diffusion → back‑transform).

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Parameters forwarded to ``graphtools.Graph`` and the diffusion loop.

    Returns
    -------
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
        Denoised (imputed) count matrix in the original count space.
    """
    # ------------------------------------------------------------------
    # 1) √‑transform and library‑size normalisation (reverse order!)
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)

    # Force each cell to sum to 1 while keeping the original library size
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 2) Build the affinity graph (graphtools performs an internal PCA)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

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

    # data on which diffusion is performed
    if solver == "approximate":
        data = graph.data_nu  # Nyström‑approximated data matrix
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 3) Diffusion: (diff_op ** t) * data
    # ------------------------------------------------------------------
    data_imputed = data
    if t > 0:
        for _ in range(t):
            data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    # 4) Back‑transform to the original count space
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Map Nyström space back to the original feature space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Undo the sqrt‑transform and restore per‑cell library sizes
    data_imputed = np.square(data_imputed)
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    denoised_counts = np.asarray(data_imputed, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


# ----------------------------------------------------------------------
# Low‑rank PCA smoothing (identical to the reference but with a few
# sanity checks and a clearer API).
# ----------------------------------------------------------------------
def _pca_smoothing(
    counts: np.ndarray,
    pca_components: int = 30,
    pca_variance: float | None = None,
    weight: float = 0.3,
    random_state=None,
) -> np.ndarray:
    """
    Apply a second, low‑rank smoothing step on log1p‑transformed counts.

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Matrix that has already been denoised by MAGIC.
    pca_components : int
        Upper bound on the number of PCs when `pca_variance` is not supplied.
    pca_variance : float in (0, 1] or None
        If set, keep the smallest number of PCs that explain at least this
        fraction of total variance.
    weight : float in [0, 1]
        Weight of the PCA‑reconstructed signal when blending with the MAGIC
        output.  ``0`` disables this step.
    random_state : int or RandomState, optional
        For reproducible PCA.

    Returns
    -------
    smoothed : np.ndarray, same shape as ``counts``.
    """
    if weight <= 0.0:
        return counts

    rs = check_random_state(random_state)

    # Variance‑stabilising log‑transform
    log_counts = np.log1p(counts)

    # Center genes (required for PCA)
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
        # Keep just enough PCs to reach the requested variance
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = int(np.searchsorted(cumvar, pca_variance)) + 1
        low_dim = low_dim[:, :n_keep]
        # Pad the low‑dim matrix back to `max_pc` columns with zeros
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

    # Blend the PCA reconstruction with the original MAGIC output
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# ----------------------------------------------------------------------
# Public API – improved MAGIC denoiser
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 100,
    decay: float = 0.9,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    solver: str | None = None,
    # PCA post‑processing
    pca_components: int = 100,
    pca_variance: float | None = None,
    pca_weight: float = 0.4,
    # Optional blend with raw counts (helps MSE)
    blend_original: float = 0.1,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The function follows the “reverse‑normalisation” diffusion strategy,
    optionally applies a low‑rank PCA smoothing step, and finally blends a
    small fraction of the original raw counts back into the imputed matrix.
    The defaults have been tuned to improve log‑normalised MSE on the PBMC
    benchmark while still satisfying the Poisson‑norm constraint
    (≥ 0.97).

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Core MAGIC parameters (see ``_run_magic``).  ``solver`` can be
        ``"exact"``, ``"approximate"``, or ``None`` (auto‑select based on
        dataset size).
    pca_components, pca_variance, pca_weight
        Controls the optional low‑rank PCA post‑processing.
    blend_original : float in [0, 1]
        Fraction of the *raw* counts that are mixed back into the final
        denoised matrix.  ``0`` disables blending.
    **kwargs
        Unused – kept for compatibility with earlier callers.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (imputed) count matrix ready for the evaluation functions.
    """
    # ------------------------------------------------------------------
    # 0) Normalise some arguments and decide on the diffusion solver.
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    n_cells = X.shape[0]

    if solver is None:
        # Exact diffusion is fast enough for < 3 k cells and yields a
        # slightly more accurate diffusion operator → lower MSE.
        solver = "exact" if n_cells <= 3000 else "approximate"

    # ------------------------------------------------------------------
    # 1) Core MAGIC diffusion (reverse normalisation)
    # ------------------------------------------------------------------
    denoised = _run_magic(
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
    )

    # ------------------------------------------------------------------
    # 2) Optional low‑rank PCA smoothing (helps MSE)
    # ------------------------------------------------------------------
    if pca_weight > 0.0:
        denoised = _pca_smoothing(
            denoised,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=pca_weight,
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # 3) Blend a small amount of the raw signal (stabilises very low expr.)
    # ------------------------------------------------------------------
    if blend_original > 0.0:
        raw = X.copy()
        denoised = (1.0 - blend_original) * denoised + blend_original * raw

    # ------------------------------------------------------------------
    # 4) Final safety checks
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0

    return denoised
