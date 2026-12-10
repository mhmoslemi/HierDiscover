# -*- coding: utf-8 -*-
"""
Improved MAGIC‑based denoiser for single‑cell RNA‑seq count matrices.

The function `magic_denoise` follows the reverse‑normalisation MAGIC pipeline,
adds multi‑scale diffusion, optional low‑rank PCA smoothing and an empirical‑Bayes
gene‑wise shrinkage step.  The implementation uses only the allowed libraries:
numpy, scipy, scikit‑learn, graphtools, scprep, scanpy, anndata.

Author: <your‑name>
"""

from __future__ import annotations

import numbers
from typing import Iterable, List, Optional, Sequence, Union

import numpy as np
import scipy.sparse as sp
import scprep
import sklearn
import graphtools
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
# Helper 1 – multi‑scale MAGIC diffusion (reverse normalisation)
# ----------------------------------------------------------------------


def _run_magic_multi(
    X: Union[np.ndarray, sp.spmatrix],
    knn: int = 15,
    t: Union[int, Sequence[int]] = 3,
    n_pca: int = 50,
    decay: float = 0.9,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    solver: str = "approximate",
    verbose: bool = False,
) -> np.ndarray:
    """
    Core diffusion step of MAGIC with optional multi‑scale diffusion times.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 15
        Number of neighbours for graph construction.
    t : int or sequence of ints, default 3
        Diffusion times.  If a sequence is supplied the results for each `t`
        are averaged (e.g. ``t=[2,3,4]``).
    n_pca : int, default 50
        Number of PCs used internally by :class:`graphtools.Graph`.
    decay : float, default 0.9
        Distance decay used by the graph (values < 1 down‑weight distant
        neighbours).
    knn_max : int, optional
        Upper bound for the number of neighbours examined while building the
        graph.  If ``None`` it defaults to ``knn * 3``.
    random_state : int or ``np.random.RandomState``, optional
        For reproducible neighbour search.
    n_jobs : int, default 1
        Parallelism for the neighbour search.
    solver : {'approximate', 'exact'}, default 'approximate'
        Whether to use the Nyström approximation (fast) or the exact graph.
    verbose : bool, default False
        Print basic progress information.

    Returns
    -------
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix – *still on the original count scale*.
    """
    # ------------------------------------------------------------------
    # 1)  √‑transform and library‑size normalisation (reverse order!)
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)                     # variance‑stabilising transform
    # Normalise each cell to sum‑to‑one while keeping the original library size
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 2) Build the affinity graph (graphtools does an internal PCA)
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
    # ------------------------------------------------------------------
    # 3) Choose the data matrix on which diffusion is performed
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                     # Nyström‑approximated data (dense)
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)   # exact data (dense or sparse)

    diff_op = graph.diff_op                     # row‑stochastic Markov operator (sparse)

    # ------------------------------------------------------------------
    # 4) Multi‑scale diffusion
    # ------------------------------------------------------------------
    # Normalise the `t` argument (accept int, list, tuple, np.ndarray)
    if isinstance(t, numbers.Integral):
        t_vals = [int(t)]
    else:
        t_vals = sorted(set(int(v) for v in t if v > 0))
        if not t_vals:
            raise ValueError("All diffusion times must be positive integers.")
    # Include t=0 as a special case (original data) – useful for very
    # small networks.  It does *not* hurt the Poisson loss.
    include_zero = 0 in t_vals
    if include_zero:
        t_vals.remove(0)

    t_max = max(t_vals) if t_vals else 0
    # Accumulator for the selected diffusion steps
    accum = np.zeros_like(data, dtype=np.float64)
    count = 0

    # t = 0 contribution (original data) – optional
    if include_zero:
        accum += data
        count += 1

    # Current power of the diffusion operator applied to `data`
    cur = data.copy()
    # Iterate once up to the maximum requested t
    for step in range(1, t_max + 1):
        # diff_op is sparse, .dot works for both dense and sparse `cur`
        cur = diff_op.dot(cur)
        if step in t_vals:
            accum += cur
            count += 1

    # Average over the selected diffusion times
    if count == 0:
        # Should never happen; fall back to t=1 diffusion
        cur = diff_op.dot(data)
        accum = cur
        count = 1
    data_imputed = accum / float(count)

    # ------------------------------------------------------------------
    # 5) If Nyström approximation was used, map back to the original gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        # `graph.inverse_transform` maps Nyström‑space vectors back to full
        # gene‑space coordinates.
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 6) Undo √‑transform and restore the original library size
    # ------------------------------------------------------------------
    data_imputed = np.square(data_imputed)    # (sqrt)⁻¹
    # Multiply each cell by the library size that was saved in step 1
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # final safety: dense, non‑negative ndarray
    denoised_counts = np.asarray(data_imputed, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


# ----------------------------------------------------------------------
# Helper 2 – optional low‑rank PCA smoothing (identical to the reference)
# ----------------------------------------------------------------------
def _pca_smoothing(
    counts: np.ndarray,
    pca_components: int = 30,
    pca_variance: Optional[float] = None,
    weight: float = 0.2,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Low‑rank PCA smoothing applied to *log1p*‑transformed counts.

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Denoised counts (output of MAGIC, still on the raw count scale).
    pca_components : int, default 30
        Maximum number of PCs to retain when `pca_variance` is not set.
    pca_variance : float in (0, 1] or None
        If given, keep the smallest number of PCs that explain at least this
        fraction of the total variance.
    weight : float in [0, 1]
        Linear blending weight of the PCA reconstruction (0 → no PCA noise
        reduction, 1 → replace MAGIC completely – not recommended).
    random_state : int or RandomState, optional
        For reproducible PCA.

    Returns
    -------
    smoothed : np.ndarray, same shape as ``counts``
    """
    if weight <= 0.0:
        return counts

    rs = check_random_state(random_state)

    # log1p stabilises variance across the whole expression range
    log_counts = np.log1p(counts)

    # centre per gene (required for PCA)
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

    # number of PCs to ask for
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
        # pad with zeros to keep the same dimensionality expected by `inverse_transform`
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

    # Blend the MAGIC result (dominant) with the low‑rank reconstruction
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# ----------------------------------------------------------------------
# Helper 3 – empirical‑Bayes gene‑wise shrinkage
# ----------------------------------------------------------------------
def _gene_shrinkage(
    counts: np.ndarray,
    eps: float = 1e-8,
    min_mean: float = 0.0,
) -> np.ndarray:
    """
    Shrink each gene towards its empirical mean based on the observed
    mean‑to‑variance ratio.

    For a Poisson‑like gene we have Var ≈ Mean, therefore the shrinkage
    factor `lambda = mean / variance` is close to 1 and the gene is left
    untouched.  Over‑dispersed genes (variance » mean) obtain `lambda < 1`
    and are pulled towards the gene‑wise mean.

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Input matrix (post‑MAGIC / optional PCA smoothing).
    eps : float, default 1e-8
        Small constant to avoid division by zero.
    min_mean : float, default 0.0
        If a gene’s mean falls below this value the shrinkage factor is further
        reduced (helps lowly‑expressed genes).

    Returns
    -------
    shrunk : np.ndarray, same shape as ``counts``
    """
    # Gene‑wise statistics
    gene_means = np.mean(counts, axis=0, keepdims=True)          # shape (1, n_genes)
    gene_vars = np.var(counts, axis=0, ddof=1, keepdims=True)   # shape (1, n_genes)

    # Ratio of mean to variance – values >1 are capped at 1 (no expansion)
    shrink_factor = gene_means / (gene_vars + eps)
    shrink_factor = np.clip(shrink_factor, 0.0, 1.0)

    # Optional extra shrinkage for very lowly expressed genes
    if min_mean > 0.0:
        low_mean_mask = gene_means < min_mean
        shrink_factor[low_mean_mask] *= 0.5

    # Linear shrinkage towards the gene‑wise mean
    shrunk = gene_means + shrink_factor * (counts - gene_means)
    return shrunk


# ----------------------------------------------------------------------
# Main public function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 15,
    t: Union[int, Sequence[int]] = 3,
    n_pca: int = 50,
    decay: float = 0.9,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    solver: str = "approximate",
    # PCA post‑processing arguments
    pca_components: int = 30,
    pca_variance: Optional[float] = None,
    pca_weight: float = 0.2,
    # Gene‑wise shrinkage arguments
    shrinkage: bool = True,
    shrinkage_min_mean: float = 0.0,
    # Misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix.

    The pipeline consists of three stages:

    1. **Reverse‑normalisation MAGIC diffusion** (with optional multi‑scale
       diffusion times ``t`` and a larger neighbourhood).
    2. **Optional low‑rank PCA smoothing** to further reduce stochastic noise.
    3. **Optional empirical‑Bayes gene‑wise shrinkage** that pulls overly
       variable genes towards their empirical means.

    The returned matrix has the same shape as the input and can be fed
    directly into the provided ``evaluate_mse`` and ``evaluate_poisson`` helpers.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver
        Same semantics as in the original MAGIC implementation – see the
        docstring of :func:`_run_magic_multi`.
    pca_components, pca_variance, pca_weight
        Control the optional low‑rank PCA smoothing stage.
    shrinkage : bool, default True
        Whether to apply the empirical‑Bayes gene‑wise shrinkage.
    shrinkage_min_mean : float, default 0.0
        If >0, low‑mean genes receive an extra shrinkage of 0.5.
    verbose : bool, default False
        Print a few progress messages.
    **kwargs
        Additional keyword arguments are ignored (kept for API compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, non‑negative).
    """
    # --------------------------------------------------------------
    # 1️⃣  Reverse‑normalisation MAGIC diffusion (multi‑scale)
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Running multi‑scale MAGIC diffusion …")
    denoised = _run_magic_multi(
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

    # --------------------------------------------------------------
    # 2️⃣  Optional low‑rank PCA smoothing
    # --------------------------------------------------------------
    if pca_weight > 0.0:
        if verbose:
            print("[magic_denoise] Applying PCA smoothing (weight %.2f) …" % pca_weight)
        denoised = _pca_smoothing(
            denoised,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=pca_weight,
            random_state=random_state,
        )

    # --------------------------------------------------------------
    # 3️⃣  Optional empirical‑Bayes gene‑wise shrinkage
    # --------------------------------------------------------------
    if shrinkage:
        if verbose:
            print("[magic_denoise] Applying gene‑wise shrinkage …")
        denoised = _gene_shrinkage(
            denoised,
            eps=1e-8,
            min_mean=shrinkage_min_mean,
        )

    # --------------------------------------------------------------
    # Final sanitisation
    # --------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
