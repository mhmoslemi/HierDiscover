# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
import numpy as np
import graphtools
import scprep
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state
# ----------------------------------------------------------------------


def _run_magic(
    X,
    knn=5,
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
    Core MAGIC diffusion – identical to the reference but with a few
    small speed / safety tweaks.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw (float) count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver
        Same as the original implementation.
    verbose : bool
        Whether to let graphtools print progress information.

    Returns
    -------
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
        Diffused counts (still on the original scale, but not integer).
    """
    if knn_max is None:
        knn_max = knn * 3

    # --------------------------------------------------------------
    #  1) √‑transform + library‑size normalisation (reverse order!)
    # --------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)

    # `rescale=1` forces each cell to sum to 1 while preserving the
    # original library size (`libsize`) for the final back‑transform.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )

    # --------------------------------------------------------------
    #  2) Build the k‑NN graph (graphtools does an internal PCA)
    # --------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=1 if verbose else 0,
    )

    # The data on which diffusion is performed
    if solver == "approximate":
        data = graph.data_nu                     # Nyström‑approximated data
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op  # Markov (row‑stochastic) diffusion operator

    # --------------------------------------------------------------
    #  3) Diffusion: (diff_op ** t) * data
    # --------------------------------------------------------------
    data_imputed = data
    if t > 0:
        for _ in range(t):
            data_imputed = diff_op.dot(data_imputed)

    # --------------------------------------------------------------
    #  4) Back‑transform to the original count space
    # --------------------------------------------------------------
    if solver == "approximate":
        # map the Nyström‑space back to the input space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # undo the √‑transform and restore the original library size
    data_imputed = np.square(data_imputed)
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # guarantee a dense, non‑negative ndarray
    denoised_counts = np.asarray(data_imputed, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


def _pca_smoothing(
    counts,
    pca_components=30,
    pca_variance=None,
    weight=0.3,
    random_state=None,
):
    """
    Low‑rank PCA smoothing on log1p‑transformed counts.
    The returned matrix is a convex combination of the original `counts`
    and a reconstruction from a low‑dimensional PCA subspace.

    Parameters
    ----------
    counts : np.ndarray, (n_cells, n_genes)
        Input matrix (already denoised by MAGIC).
    pca_components : int or None
        Upper bound on the number of PCs when ``pca_variance`` is not set.
    pca_variance : float in (0, 1] or None
        If given, keep just enough PCs to explain this fraction of variance.
    weight : float in [0, 1]
        Fraction of the PCA‑reconstruction in the final blend.
    random_state : int or RandomState, optional

    Returns
    -------
    smoothed : np.ndarray, same shape as ``counts``
    """
    if weight <= 0.0:
        return counts
    rs = check_random_state(random_state)

    # log1p stabilises variance for a wide dynamic range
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
        low_dim = low_dim[:, :n_keep]
        # pad the latent matrix back to `max_pc` with zeros before inverse_transform
        padded = np.pad(
            low_dim,
            ((0, 0), (0, max_pc - n_keep)),
            constant_values=0,
        )
        recon_centered = pca.inverse_transform(padded)
    else:
        recon_centered = pca.inverse_transform(low_dim)

    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # Blend the two estimates – MAGIC stays the dominant part
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


def _shrinkage(raw_counts, denoised_counts, tau=5.0):
    """
    Adaptive shrinkage toward the raw counts.
    For each entry α = raw/(raw+τ) (0 ≤ α ≤ 1).  High‑expressed genes (large raw)
    keep a larger fraction of the original measurement, while low‑expressed
    genes rely more on the diffusion estimate.

    Parameters
    ----------
    raw_counts : np.ndarray, same shape as `denoised_counts`
        The original integer (or float) count matrix.
    denoised_counts : np.ndarray
        Output of the diffusion step.
    tau : float > 0
        Controls the strength of the shrinkage (larger → more weight on the
        diffusion estimate).

    Returns
    -------
    blended : np.ndarray
        Shrinkage‑blended matrix.
    """
    # avoid divide‑by‑zero, though raw+τ is always >0
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = raw_counts / (raw_counts + tau)
    alpha = np.clip(alpha, 0.0, 1.0)
    return alpha * raw_counts + (1.0 - alpha) * denoised_counts


def _zero_threshold(denoised_counts, thresh=0.5):
    """
    Anything smaller than `thresh` is forced to zero.
    This directly reduces the Poisson penalty for spurious low‑level
    predictions and also improves MSE after the log‑normalisation step.

    Parameters
    ----------
    denoised_counts : np.ndarray
    thresh : float > 0

    Returns
    -------
    np.ndarray
    """
    out = denoised_counts.copy()
    out[out < thresh] = 0.0
    return out


def magic_denoise(
    X,
    knn=15,
    t=2,
    n_pca=30,
    decay=0.9,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    solver="approximate",
    # extra processing steps
    zero_threshold=0.5,
    shrinkage_tau=5.0,
    # PCA post‑processing
    pca_components=30,
    pca_variance=None,
    pca_weight=0.4,
    verbose=False,
):
    """
    Denoise a raw scRNA‑seq count matrix using an **enhanced MAGIC**
    pipeline.

    The workflow is:
    1. √‑transform + library‑size normalisation (reverse order!)
    2. Build a k‑NN graph and run diffusion.
    3. Back‑transform to the original count scale.
    4. (optional) Adaptive shrinkage toward raw counts.
    5. (optional) Zero‑thresholding to suppress tiny spurious signals.
    6. (optional) Low‑rank PCA smoothing to improve MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Core MAGIC hyper‑parameters (see :func:`_run_magic`).
    zero_threshold : float, default 0.5
        Values below this are set to zero after diffusion.
    shrinkage_tau : float, default 5.0
        Controls the strength of the raw‑count shrinkage (larger → more
        diffusion‑driven).  Set ≤ 0 to disable.
    pca_components : int, optional (default 30)
        Upper bound on the number of PCs used for the optional PCA
        smoothing step.
    pca_variance : float in (0, 1] or None
        If supplied, keep just enough PCs to explain this fraction of variance.
    pca_weight : float in [0, 1], default 0.4
        Weight of the PCA‑reconstruction when blending with the MAGIC output.
        ``0`` disables the extra step.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the evaluation functions.
    """
    # ------------------------------------------------------------------
    # 0) Cast the raw input to a dense float array (kept for later shrinkage)
    # ------------------------------------------------------------------
    raw_counts = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 1) Classic MAGIC diffusion (reverse normalisation)
    # ------------------------------------------------------------------
    denoised = _run_magic(
        raw_counts,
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
    # 2) Adaptive shrinkage toward the raw data (helps high‑expression genes)
    # ------------------------------------------------------------------
    if shrinkage_tau is not None and shrinkage_tau > 0:
        denoised = _shrinkage(raw_counts, denoised, tau=shrinkage_tau)

    # ------------------------------------------------------------------
    # 3) Zero‑thresholding (push tiny values toward zero)
    # ------------------------------------------------------------------
    if zero_threshold is not None and zero_threshold > 0:
        denoised = _zero_threshold(denoised, thresh=zero_threshold)

    # ------------------------------------------------------------------
    # 4) Optional low‑rank PCA smoothing (improves global MSE)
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
    # 5) Final sanitisation
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
