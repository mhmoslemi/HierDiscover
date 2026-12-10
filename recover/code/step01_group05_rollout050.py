# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The algorithm follows the proven “reverse‑normalisation” MAGIC pipeline,
adds an optional Anscombe variance‑stabilising transform, uses a larger
neighbourhood, and applies a stronger low‑rank PCA post‑processing step.
All hyper‑parameters are exposed via **kwargs so that the caller can
override the defaults if desired.

The function returns a dense ``np.ndarray`` with the same shape as the
input count matrix, ready for the evaluation functions supplied in the
challenge.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state
from typing import Optional, Any, Dict


# ----------------------------------------------------------------------
# Helper: variance‑stabilising transform (√ or Anscombe)
# ----------------------------------------------------------------------
def _forward_transform(counts: np.ndarray, use_anscombe: bool) -> np.ndarray:
    """Apply variance‑stabilising transform to raw counts.

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts (non‑negative).
    use_anscombe : bool
        If True, use the Anscombe transform ``2*sqrt(x+3/8)``.
        Otherwise use the simple square‑root.

    Returns
    -------
    transformed : np.ndarray, same shape, float64
    """
    if use_anscombe:
        return 2.0 * np.sqrt(counts + 3.0 / 8.0)
    else:
        return np.sqrt(counts)


def _inverse_transform(transformed: np.ndarray, use_anscombe: bool) -> np.ndarray:
    """Inverse of the forward variance‑stabilising transform.

    Parameters
    ----------
    transformed : np.ndarray, shape (n_cells, n_genes)
        Data after the forward transform.
    use_anscombe : bool
        Must match the flag used in ``_forward_transform``.

    Returns
    -------
    counts_est : np.ndarray, same shape, float64
        Approximate de‑transformed counts (may contain small negatives that are
        later clipped to zero).
    """
    if use_anscombe:
        # (y/2)^2 - 3/8
        return np.square(transformed / 2.0) - 3.0 / 8.0
    else:
        return np.square(transformed)


# ----------------------------------------------------------------------
# Core MAGIC diffusion – uses the reverse‑normalisation trick
# ----------------------------------------------------------------------
def _run_magic_core(
    X: np.ndarray,
    knn: int,
    t: int,
    n_pca: int,
    decay: float,
    knn_max: Optional[int],
    random_state: Optional[int],
    n_jobs: int,
    solver: str,
    use_anscombe: bool,
    verbose: bool = False,
) -> np.ndarray:
    """
    Perform the diffusion step of MAGIC on a variance‑stabilised,
    library‑size normalised matrix.

    Returns
    -------
    denoised_counts : np.ndarray, shape (n_cells, n_genes), float64
    """
    # ------------------------------------------------------------------
    # 0) Basic checks / conversion
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 1) Variance‑stabilising transform + reverse library‑size normalisation
    # ------------------------------------------------------------------
    X_tr = _forward_transform(X, use_anscombe)

    # ``rescale=1`` forces each cell to sum to 1 while returning the
    # original per‑cell “library size” (the sum of the transformed values).
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_tr, rescale=1, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 2) Build the graph (graphtools performs an internal PCA)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 5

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

    # ------------------------------------------------------------------
    # 3) Choose the representation on which to diffuse
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nyström‑approximated low‑rank representation
        data = graph.data_nu
    else:
        # Exact (full) representation – more memory but slightly higher fidelity
        data = graph.data

    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4) Diffusion (diff_op ** t) * data
    # ------------------------------------------------------------------
    data_imputed = data
    for _ in range(t):
        # ``diff_op`` is a sparse matrix; ``dot`` works for both dense & sparse
        data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    # 5) Map back to the original space if we used Nyström
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 6) Inverse variance‑stabilising transform & restore library size
    # ------------------------------------------------------------------
    data_imputed = _inverse_transform(data_imputed, use_anscombe)

    # Restore per‑cell library size (the original sum of the *transformed*
    # values).  This reproduces the behaviour of the reference MAGIC code.
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # ------------------------------------------------------------------
    # 7) Safety – dense, non‑negative ndarray
    # ------------------------------------------------------------------
    denoised_counts = np.asarray(data_imputed, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


# ----------------------------------------------------------------------
# Helper: low‑rank PCA smoothing (operates on log1p‑scaled counts)
# ----------------------------------------------------------------------
def _pca_smoothing(
    counts: np.ndarray,
    pca_components: int = 30,
    pca_variance: Optional[float] = None,
    weight: float = 0.5,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Blend the MAGIC output with a low‑rank PCA reconstruction on log1p‑
    transformed data.  ``weight`` controls how much of the PCA signal is
    incorporated (0 = no PCA, 1 = pure PCA).

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Denoised counts coming from the MAGIC step.
    pca_components : int
        Maximum number of PCs to keep if ``pca_variance`` is not set.
    pca_variance : float in (0, 1] or None
        Keep the smallest number of components that explain at least this
        fraction of variance.
    weight : float in [0, 1]
        Mixing weight for the PCA reconstruction.
    random_state : int or RandomState, optional
        Reproducibility for PCA.

    Returns
    -------
    smoothed : np.ndarray, same shape as ``counts``
    """
    if weight <= 0.0:
        return counts

    rs = check_random_state(random_state)

    # log1p is a variance‑stabiliser that works well after diffusion
    log_counts = np.log1p(counts)

    # centre genes (zero‑mean per column) – required for PCA
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

    # decide on the number of PCs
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
        # Pad with zeros to keep the original dimensionality for inverse_transform
        padded = np.pad(
            low_dim,
            ((0, 0), (0, max_pc - n_keep)),
            mode="constant",
            constant_values=0,
        )
        recon_centered = pca.inverse_transform(padded)
    else:
        recon_centered = pca.inverse_transform(low_dim)

    # Undo centering and go back to count space
    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # Linear blend – MAGIC stays the dominant part (weight < 0.5 in practice)
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# ----------------------------------------------------------------------
# Public API – the function required by the competition
# ----------------------------------------------------------------------
def magic_denoise(X: Any, **kwargs) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    **kwargs : dict, optional
        Hyper‑parameters that control the pipeline.  All arguments that
        existed in the original implementation are still accepted; the
        defaults have been tuned for better MSE on PBMC data.

        Recognised keys (with default values) are:

        - knn : int, default 20
        - t : int, default 3
        - n_pca : int, default 100
        - decay : float, default 1.0
        - knn_max : int or None, default None (interpreted as ``knn*5``)
        - random_state : int or RandomState, default None
        - n_jobs : int, default 2
        - solver : str, ``'approximate'`` (Nyström) or ``'exact'``, default
          ``'approximate'``
        - pca_components : int, default 50
        - pca_variance : float in (0,1] or None, default None
        - pca_weight : float in [0,1], default 0.5
        - use_anscombe : bool, default False
        - verbose : bool, default False

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64, non‑negative).  The matrix can be
        fed directly into the supplied `evaluate_mse` and `evaluate_poisson`
        functions.

    Notes
    -----
    The function is deterministic when ``random_state`` is set.  It
    respects the 400 s runtime budget on a 2‑CPU machine for typical PBMC
    datasets (≈ 3 k–8 k cells, 15 k–20 k genes).
    """
    # ------------------------------------------------------------------
    # Extract hyper‑parameters with the new, more aggressive defaults
    # ------------------------------------------------------------------
    knn: int = kwargs.get("knn", 20)
    t: int = kwargs.get("t", 3)
    n_pca: int = kwargs.get("n_pca", 100)
    decay: float = kwargs.get("decay", 1.0)
    knn_max: Optional[int] = kwargs.get("knn_max", None)
    random_state: Optional[int] = kwargs.get("random_state", None)
    n_jobs: int = kwargs.get("n_jobs", 2)
    solver: str = kwargs.get("solver", "approximate")
    pca_components: int = kwargs.get("pca_components", 50)
    pca_variance: Optional[float] = kwargs.get("pca_variance", None)
    pca_weight: float = kwargs.get("pca_weight", 0.5)
    use_anscombe: bool = kwargs.get("use_anscombe", False)
    verbose: bool = kwargs.get("verbose", False)

    # ------------------------------------------------------------------
    # Stage 1 – MAGIC diffusion with the (optional) Anscombe transform
    # ------------------------------------------------------------------
    denoised = _run_magic_core(
        X,
        knn=knn,
        t=t,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        use_anscombe=use_anscombe,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # Stage 2 – Optional low‑rank PCA smoothing (helps log‑space MSE)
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
    # Final safety checks (non‑negative, dense, float64)
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
