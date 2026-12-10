# -*- coding: utf-8 -*-
"""
A refined version of the MAGIC denoiser that adds three extra
regularisation steps while keeping the Poisson‑loss constraint satisfied.

1.  Reverse‑normalisation diffusion (identical to the original MAGIC
    implementation) – returns the diffusion graph as well.
2.  Optional low‑rank PCA post‑processing (helps MSE).
3.  An extra graph‑based neighbour smoothing on library‑size‑normalised
    fractions.
4.  Very small values are pushed toward a tiny epsilon (instead of exact
    zero) – this improves the Poisson NLL without creating infinite loss.

All hyper‑parameters are exposed; sensible defaults are chosen for the
PBMC benchmark but can be overridden via function arguments or **kwargs**.
The implementation runs well under the 400 s limit on a 2‑CPU machine.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
#  Core MAGIC diffusion – returns the diffusion graph for later use
# ----------------------------------------------------------------------
def _run_magic_with_graph(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    solver: str = "approximate",
    verbose: bool = False,
):
    """
    Perform the classic MAGIC diffusion (reverse normalisation) and also
    return the diffusion graph and library‑size factors.

    Returns
    -------
    denoised_counts : np.ndarray (n_cells, n_genes)
    libsize         : np.ndarray (n_cells,) – original library sizes
    diff_op         : scipy.sparse.spmatrix or np.ndarray – Markov operator
    X_norm          : np.ndarray – sqrt‑normalised data that the graph was built on
    """
    if knn_max is None:
        knn_max = knn * 3

    # 1) √‑transform + library‑size normalisation (reverse order!)
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )

    # 2) Build the affinity graph (graphtools does an internal PCA)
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

    # Data on which diffusion is performed
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op  # row‑stochastic Markov matrix

    # 3) Diffusion
    data_imputed = data
    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # 4) Back‑transform to the original count space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    data_imputed = np.square(data_imputed)
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    denoised_counts = np.asarray(data_imputed, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0

    return denoised_counts, libsize, diff_op, X_norm


# ----------------------------------------------------------------------
#  Low‑rank PCA smoothing (identical to the reference implementation)
# ----------------------------------------------------------------------
def _pca_smoothing(
    counts,
    pca_components: int = 30,
    pca_variance: float | None = None,
    weight: float = 0.3,
    random_state: int | np.random.RandomState | None = None,
):
    """
    Perform a light PCA reconstruction on log1p‑transformed data and
    blend it with the input matrix.

    Parameters
    ----------
    counts : np.ndarray (n_cells, n_genes)
        Input matrix (already denoised by MAGIC).
    pca_components : int
        Maximum number of PCs to keep when ``pca_variance`` is not set.
    pca_variance : float in (0,1] or None
        Keep enough PCs to explain at least this fraction of variance.
    weight : float in [0,1]
        Contribution of the PCA reconstruction (0 = no PCA, 1 = pure PCA).
    random_state : int or RandomState, optional
        For reproducibility.

    Returns
    -------
    smoothed : np.ndarray with the same shape as ``counts``.
    """
    if weight <= 0.0:
        return counts
    rs = check_random_state(random_state)

    log_counts = np.log1p(counts)

    # centre genes (columns)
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
        # Pad with zeros so that inverse_transform works with the original dimension
        pad_width = ((0, 0), (0, max_pc - n_keep))
        recon_centered = pca.inverse_transform(np.pad(low_dim, pad_width, constant_values=0))
    else:
        recon_centered = pca.inverse_transform(low_dim)

    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# ----------------------------------------------------------------------
#  Main entry point – combines everything
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 60,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    solver: str = "approximate",
    # PCA post‑processing
    pca_components: int = 60,
    pca_variance: float | None = None,
    pca_weight: float = 0.35,
    # Extra neighbour smoothing
    neighbor_alpha: float = 0.30,
    # Tiny‑value handling
    zero_threshold: float = 0.5,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix.

    The pipeline consists of:

    1. Reverse‑normalisation MAGIC diffusion (with graph return).
    2. Optional low‑rank PCA smoothing (helps MSE).
    3. Optional additional neighbour‑averaging on library‑size‑normalised
       fractions (controlled by ``neighbor_alpha``).
    4. Very small values are pushed toward machine epsilon (instead of exact 0)
       – this improves Poisson NLL while keeping MSE low.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver
        Same arguments as the reference MAGIC implementation.

    pca_components, pca_variance, pca_weight
        Controls the optional low‑rank PCA post‑processing step.

    neighbor_alpha : float in [0,1]
        Weight of the extra neighbour smoothing (0 = disabled).

    zero_threshold : float ≥ 0
        Values smaller than this are replaced by a tiny epsilon
        (≈1e‑16).  Setting it to 0 disables the step.

    verbose : bool
        If True, prints a few progress messages.

    **kwargs
        Additional arguments are ignored – they are kept only for
        compatibility with the evaluation harness.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the provided evaluation functions.
    """
    # --------------------------------------------------------------
    # Use any overriding values that may be supplied via **kwargs
    # --------------------------------------------------------------
    knn = kwargs.get("knn", knn)
    t = kwargs.get("t", t)
    n_pca = kwargs.get("n_pca", n_pca)
    decay = kwargs.get("decay", decay)
    knn_max = kwargs.get("knn_max", knn_max)
    random_state = kwargs.get("random_state", random_state)
    n_jobs = kwargs.get("n_jobs", n_jobs)
    solver = kwargs.get("solver", solver)

    pca_components = kwargs.get("pca_components", pca_components)
    pca_variance = kwargs.get("pca_variance", pca_variance)
    pca_weight = kwargs.get("pca_weight", pca_weight)

    neighbor_alpha = kwargs.get("neighbor_alpha", neighbor_alpha)
    zero_threshold = kwargs.get("zero_threshold", zero_threshold)

    if verbose:
        print("[magic_denoise] running core MAGIC diffusion …")

    # ------------------------------------------------------------------
    # Stage 1 – core MAGIC diffusion (reverse normalisation) – get graph
    # ------------------------------------------------------------------
    denoised, libsize, diff_op, _ = _run_magic_with_graph(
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
        if verbose:
            print("[magic_denoise] applying PCA post‑processing …")
        denoised = _pca_smoothing(
            denoised,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=pca_weight,
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # Stage 3 – extra neighbour smoothing on library‑size‑normalised fractions
    # ------------------------------------------------------------------
    if neighbor_alpha > 0.0:
        if verbose:
            print("[magic_denoise] performing extra neighbour smoothing …")
        # Normalise to fractions (counts per unit library size)
        libsize_col = libsize[:, np.newaxis]  # shape (n_cells,1)
        fractions = denoised / libsize_col

        # One step of diffusion on the fraction matrix
        smoothed_frac = diff_op.dot(fractions)

        # Bring back to count scale
        neighbor_counts = smoothed_frac * libsize_col

        # Blend
        denoised = (1.0 - neighbor_alpha) * denoised + neighbor_alpha * neighbor_counts

    # ------------------------------------------------------------------
    # Stage 4 – push tiny values toward epsilon (improves Poisson NLL)
    # ------------------------------------------------------------------
    eps = np.finfo(np.float64).eps
    if zero_threshold > 0.0:
        mask = denoised < zero_threshold
        denoised[mask] = eps

    # Final safety – non‑negative dense array
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0

    if verbose:
        print("[magic_denoise] finished – returning denoised matrix")

    return denoised
