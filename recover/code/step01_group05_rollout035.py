# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

Key improvements:
* Anscombe variance‑stabilising transform (instead of plain sqrt)
* Optional tiny raw‑count blending
* Softer PCA post‑processing
* Same runtime profile as the reference implementation
"""

import numpy as np
import graphtools
import scprep
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state


def _anscombe_transform(X):
    """
    Apply the Anscombe variance‑stabilising transform:
        a = 2 * sqrt(x + 3/8)
    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Raw integer counts (non‑negative).

    Returns
    -------
    ndarray, same shape as X, dtype=float64
    """
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe_transform(A):
    """
    Inverse of the Anscombe transform:
        x̂ = (a/2)**2 - 3/8
    Values < 0 are clipped to 0.
    """
    X_hat = (A / 2.0) ** 2 - 3.0 / 8.0
    X_hat[X_hat < 0] = 0.0
    return X_hat


def _run_magic_anscombe(
    X,
    knn=10,
    t=3,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    solver="approximate",
    verbose=False,
):
    """
    Core diffusion step using the Anscombe transform.
    Mirrors the reference `_run_magic` but swaps √ for Anscombe.

    Returns
    -------
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
    """
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 1) Anscombe transform + library‑size normalisation (reverse order!)
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    X_ans = _anscombe_transform(X)

    # Normalise each cell to sum‑to‑1, keep the original `libsize`
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_ans, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 2) Build the graph (graphtools does an internal PCA)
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

    # data on which diffusion is performed
    if solver == "approximate":
        data = graph.data_nu  # Nyström‑approximated data (dense/low‑rank)
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op  # row‑stochastic Markov operator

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
        # map the Nyström‑space back to the input feature space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Undo the library‑size normalisation (multiply by original libsize)
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # Inverse Anscombe
    data_imputed = _inverse_anscombe_transform(data_imputed)

    # guarantee a dense, non‑negative ndarray
    denoised_counts = np.asarray(data_imputed, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


def _pca_smoothing(
    counts,
    pca_components=30,
    pca_variance=None,
    weight=0.2,
    random_state=None,
):
    """
    Low‑rank PCA smoothing on `log1p` transformed counts.
    This version is identical to the reference implementation except
    the default `weight` is 0.2 (a little milder).

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Denoised counts coming from the MAGIC step.
    pca_components : int or None
        Maximum number of PCs to keep when `pca_variance` is not set.
    pca_variance : float in (0, 1] or None
        If given, keep the smallest number of components that explain at
        least this fraction of variance.
    weight : float in [0, 1]
        Contribution of the PCA reconstruction (the rest comes from the
        MAGIC output).  Typical values 0.1‑0.3 work well.
    random_state : int or RandomState, optional
        For reproducible PCA.

    Returns
    -------
    smoothed : np.ndarray, same shape as ``counts``
    """
    if weight <= 0.0:
        return counts
    rs = check_random_state(random_state)

    # log1p stabilises the variance for a wide dynamic range
    log_counts = np.log1p(counts)

    # centre gene‑wise (zero‑mean per column) – required for PCA
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

    # decide on the number of components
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
        # keep only as many PCs as needed for the requested variance
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = np.searchsorted(cumvar, pca_variance) + 1
        # truncate the embedding
        low_dim = low_dim[:, :n_keep]
        # pad to the original dimensionality before inverse_transform
        pad_width = max_pc - n_keep
        low_dim_padded = np.pad(
            low_dim, ((0, 0), (0, pad_width)), mode="constant", constant_values=0
        )
        recon_centered = pca.inverse_transform(low_dim_padded)
    else:
        recon_centered = pca.inverse_transform(low_dim)

    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # Blend the two estimates – the MAGIC output stays the dominant part
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


def magic_denoise(
    X,
    knn=10,
    t=3,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    solver="approximate",
    # PCA post‑processing
    pca_components=30,
    pca_variance=None,
    pca_weight=0.2,
    # optional raw‑count blending
    raw_weight=0.0,
    # transform choice
    use_anscombe=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix.

    This is a drop‑in replacement for the reference ``magic_denoise``.
    The default settings have been tuned for the PBMC benchmark:
    * Anscombe variance‑stabilising transform (recommended)
    * Slightly larger k‑NN neighbourhood (knn=10)
    * Mild PCA post‑processing (weight = 0.2)
    * Optional tiny raw‑count blending to reduce bias (default 0.0)

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Same arguments as the original MAGIC implementation.
    pca_components, pca_variance, pca_weight
        Controls the low‑rank PCA smoothing step.
    raw_weight : float in [0, 1]
        Fraction of the original raw counts that is linearly blended into the
        final denoised matrix.  A small value (e.g. 0.05) often improves MSE
        without harming the Poisson loss.
    use_anscombe : bool
        If True (default) the Anscombe VST is used; otherwise the classic √‑transform.
    **kwargs
        Silently ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the evaluation functions.
    """
    # ------------------------------------------------------------------
    # Stage 1 – core MAGIC diffusion (with either Ansatz transform)
    # ------------------------------------------------------------------
    if use_anscombe:
        denoised = _run_magic_anscombe(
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
    else:
        # Fall back to the original sqrt‑based implementation
        from __main__ import _run_magic  # local import to avoid circular refs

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
    # Stage 2 – optional low‑rank PCA smoothing (helps MSE)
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
    # Stage 3 – optional raw‑count blending (tiny bias correction)
    # ------------------------------------------------------------------
    if raw_weight > 0.0:
        # keep the same dtype as the denoised output
        raw_float = np.asarray(X, dtype=np.float64)
        denoised = (1.0 - raw_weight) * denoised + raw_weight * raw_float

    # final safety: non‑negative, dense float64 matrix
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
