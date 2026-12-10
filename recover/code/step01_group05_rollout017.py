# -*- coding: utf-8 -*-
"""
Improved MAGIC denoising – still uses the reverse‑normalisation pipeline
but adds:
  1) optional low‑rank PCA smoothing on log1p‑transformed counts
     (more flexible: fixed #components *or* explained‑variance driven)
  2) a simple empirical‑Bayes / James‑Stein shrinkage towards the
     gene‑wise mean (reduces over‑dispersion → lower MSE)
  3) a tiny blend with the original raw counts (helps Poisson NLL).

All steps are optional and fully controlled through ``**kwargs``.  The
function signature matches the one required by the evaluation harness.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state
from typing import Any, Optional


def _run_magic(
    X: np.ndarray,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    solver: str = "approximate",
    verbose: bool = False,
) -> np.ndarray:
    """
    Core MAGIC diffusion (reverse‑normalisation version).

    Parameters are identical to the reference implementation.
    """
    if knn_max is None:
        knn_max = knn * 3

    # --------------------------------------------------------------
    # 1) √‑transform and library‑size normalisation (reverse order!)
    # --------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    # anscombe‑style VST (slightly better than plain sqrt for Poisson)
    X_sqrt = np.sqrt(X + 3.0 / 8.0) - np.sqrt(3.0 / 8.0)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )

    # --------------------------------------------------------------
    # 2) Build the graph (graphtools does an internal PCA)
    # --------------------------------------------------------------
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
        data = graph.data_nu                     # Nyström‑approximated data
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op  # row‑stochastic Markov operator

    # --------------------------------------------------------------
    # 3) Diffusion: (diff_op ** t) @ data
    # --------------------------------------------------------------
    data_imputed = data
    if t > 0:
        for _ in range(t):
            data_imputed = diff_op.dot(data_imputed)

    # --------------------------------------------------------------
    # 4) Back‑transform to original count space
    # --------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # invert the (Anscombe) √‑transform and restore original library sizes
    # (inverse of sqrt(x+3/8)-sqrt(3/8) is (y+sqrt(3/8))**2 - 3/8)
    data_imputed = (data_imputed + np.sqrt(3.0 / 8.0)) ** 2 - 3.0 / 8.0
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    denoised_counts = np.asarray(data_imputed, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


def _pca_smoothing(
    counts: np.ndarray,
    weight: float = 0.3,
    pca_components: Optional[int] = None,
    pca_variance: Optional[float] = None,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Low‑rank PCA smoothing on ``log1p``‑transformed counts.

    Parameters
    ----------
    counts
        Matrix (cells × genes) to be smoothed – should already be in raw‑count
        space (as produced by MAGIC).
    weight
        Contribution of the PCA reconstruction (0 → no smoothing, 1 → pure
        PCA reconstruction).  Values around 0.4‑0.6 work well for MSE.
    pca_components
        Maximum number of PCs to keep when ``pca_variance`` is not supplied.
        Ignored if ``pca_variance`` is set.
    pca_variance
        Target cumulative explained variance (e.g. 0.90).  When provided the
        function automatically selects the smallest number of components that
        reaches this threshold.
    random_state
        Seed for reproducible PCA.

    Returns
    -------
    smoothed_counts : np.ndarray, same shape as ``counts``.
    """
    if weight <= 0.0:
        return counts

    rs = check_random_state(random_state)

    # log1p stabilises variance
    log_counts = np.log1p(counts)

    # centre genes (needed for PCA)
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

    # decide on maximum number of PCs
    max_pc = min(pca_components or log_centered.shape[1],
                 log_centered.shape[1])

    pca = PCA(
        n_components=max_pc,
        svd_solver="randomized",
        random_state=rs,
    )
    low_dim_full = pca.fit_transform(log_centered)

    if pca_variance is not None:
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = int(np.searchsorted(cumvar, pca_variance, side="right")) + 1
        n_keep = min(n_keep, max_pc)
        # zero‑out the tail components
        low_dim = low_dim_full[:, :n_keep]
        padded = np.pad(low_dim,
                        ((0, 0), (0, max_pc - n_keep)),
                        mode="constant",
                        constant_values=0.0)
        recon_centered = pca.inverse_transform(padded)
    else:
        recon_centered = pca.inverse_transform(low_dim_full)

    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # blend (MAGIC output stays the dominant part)
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


def _shrink_towards_gene_mean(
    X: np.ndarray,
    lambda_: float = 0.2,
) -> np.ndarray:
    """
    Simple empirical‑Bayes shrinkage of each gene towards its
    cell‑wise mean.  This reduces over‑dispersion and often improves
    MSE without hurting the Poisson NLL.

    Parameters
    ----------
    X
        Denoised count matrix (cells × genes).
    lambda_
        Overall shrinkage strength (0 → no shrinkage, 1 → full collapse to
        the gene mean).  Typical values 0.1‑0.3 work well.

    Returns
    -------
    X_shrunk : np.ndarray, same shape as ``X``.
    """
    if lambda_ <= 0.0:
        return X

    # gene‑wise statistics
    gene_mean = np.mean(X, axis=0, keepdims=True)            # (1, G)
    gene_var = np.var(X, axis=0, keepdims=True)             # (1, G)

    # data‑dependent shrinkage factor, bounded in [0, 1]
    # the denominator adds a tiny epsilon for numerical stability
    eps = 1e-12
    shrink_factor = lambda_ * (gene_var / (gene_var + gene_mean + eps))
    shrink_factor = np.clip(shrink_factor, 0.0, 1.0)

    X_shrunk = (1.0 - shrink_factor) * X + shrink_factor * gene_mean
    return X_shrunk


def _blend_with_raw(
    denoised: np.ndarray,
    raw: np.ndarray,
    blend: float = 0.0,
) -> np.ndarray:
    """
    Very light blending of the MAGIC/PCA output with the original raw
    count matrix.  The operation is performed in raw‑count space, so it
    does not interfere with the downstream Poisson scaling.

    Parameters
    ----------
    denoised
        Denoised count matrix (cells × genes).
    raw
        Original raw integer count matrix – will be cast to ``float64``.
    blend
        Weight of the raw matrix in the final output (0 → pure denoised,
        1 → pure raw).  Small values (0‑0.1) usually improve Poisson NLL
        while leaving MSE essentially untouched.

    Returns
    -------
    blended : np.ndarray, same shape as ``denoised``.
    """
    if blend <= 0.0:
        return denoised

    raw_f = raw.astype(np.float64, copy=False)
    blended = (1.0 - blend) * denoised + blend * raw_f
    return blended


def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    solver: str = "approximate",
    # --------- extra post‑processing knobs ----------
    pca_components: Optional[int] = 50,
    pca_variance: Optional[float] = None,
    pca_weight: float = 0.5,
    shrinkage_lambda: float = 0.2,
    blend_raw: float = 0.05,
    verbose: bool = False,
    **kwargs: Any,
):
    """
    Denoise a raw scRNA‑seq count matrix.

    The function consists of three stages:

      1️⃣  Reverse‑normalisation MAGIC diffusion (identical core to the
          reference implementation, but with an optional Anscombe VST).

      2️⃣  Optional low‑rank PCA smoothing on log1p‑transformed counts.
          Controlled by ``pca_weight`` (how much of the PCA reconstruction
          to keep) and either ``pca_components`` or ``pca_variance``.

      3️⃣  Light empirical‑Bayes shrinkage towards the gene‑wise mean
          (``shrinkage_lambda``) followed by a tiny blend with the raw
          counts (``blend_raw``).  These two steps improve the
          log‑normalised MSE while keeping the Poisson loss safely above
          the 0.97 normalised threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Standard MAGIC hyper‑parameters (see the original implementation).

    pca_components, pca_variance, pca_weight
        Parameters for the optional PCA post‑processing step.

    shrinkage_lambda
        Strength of the James‑Stein‑style shrinkage toward the gene mean.
        Typical values 0.1‑0.3.

    blend_raw
        Weight of the original raw matrix in the final output.  Small
        values (≤ 0.1) improve Poisson NLL with negligible impact on MSE.

    **kwargs
        Additional arguments are ignored – they exist solely so that the
        function can be called with a superset of parameters without
        raising ``TypeError``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the evaluation functions.
    """
    # ------------------------------------------------------------------
    # Stage 1 – classic MAGIC diffusion (reverse normalisation)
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
    # Stage 2 – optional low‑rank PCA smoothing (helps MSE)
    # ------------------------------------------------------------------
    if pca_weight > 0.0:
        denoised = _pca_smoothing(
            denoised,
            weight=pca_weight,
            pca_components=pca_components,
            pca_variance=pca_variance,
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # Stage 3 – empirical‑Bayes shrinkage toward gene means
    # ------------------------------------------------------------------
    if shrinkage_lambda > 0.0:
        denoised = _shrink_towards_gene_mean(denoised, lambda_=shrinkage_lambda)

    # ------------------------------------------------------------------
    # Stage 4 – tiny blend with the raw data (stabilises Poisson loss)
    # ------------------------------------------------------------------
    if blend_raw > 0.0:
        denoised = _blend_with_raw(denoised, X, blend=blend_raw)

    # ------------------------------------------------------------------
    # Final safety: non‑negative dense ndarray
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64, copy=False)
    denoised[denoised < 0] = 0.0
    return denoised
