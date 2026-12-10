import numpy as np
import graphtools
import scprep
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state
from typing import Optional

# ----------------------------------------------------------------------
# 1. Core MAGIC diffusion (reverse normalisation)
# ----------------------------------------------------------------------
def _run_magic(
    X: np.ndarray,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    solver: str = "approximate",
    verbose: bool = False,
) -> np.ndarray:
    """
    Perform the diffusion step of MAGIC on raw counts.
    Returns a dense matrix of the same shape as ``X`` (raw‑count scale).
    """
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # √‑transform and library‑size normalisation (reverse order!)
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)

    # rescale=1 → each cell normalised to sum = 1, library sizes kept in
    # ``libsize`` for the final back‑transform.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # Build the cell‑graph (graphtools does an internal PCA)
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

    # Data on which diffusion will be performed
    if solver == "approximate":
        data = graph.data_nu                     # Nyström‑approximated data
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op                     # Markov diffusion operator
    # ------------------------------------------------------------------
    # Diffusion: (diff_op ** t) @ data
    # ------------------------------------------------------------------
    data_imputed = data
    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    # Back‑transform to raw‑count space
    # ------------------------------------------------------------------
    if solver == "approximate":
        # map Nyström space back to the original space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Undo √‑transform and restore original library sizes
    data_imputed = np.square(data_imputed)
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # Guarantee a dense, non‑negative ndarray
    denoised = np.asarray(data_imputed, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised


# ----------------------------------------------------------------------
# 2. Low‑rank PCA post‑processing (optional)
# ----------------------------------------------------------------------
def _pca_smoothing(
    counts: np.ndarray,
    pca_components: int = 60,
    pca_variance: Optional[float] = None,
    weight: float = 0.5,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Perform a low‑rank reconstruction on ``counts`` after log1p.
    ``weight`` controls the contribution of the PCA reconstruction.
    """
    if weight <= 0.0:
        return counts

    rs = check_random_state(random_state)

    # log1p stabilises the variance over many orders of magnitude
    log_counts = np.log1p(counts)

    # centre per‑gene (required for PCA)
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

    # number of PCs to keep
    max_pc = min(pca_components, log_centered.shape[1])
    pca = PCA(
        n_components=max_pc,
        svd_solver="randomized",
        random_state=rs,
    )
    low_dim = pca.fit_transform(log_centered)

    if pca_variance is not None:
        # keep just enough components to explain the requested variance
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = np.searchsorted(cumvar, pca_variance) + 1
        low_dim = low_dim[:, :n_keep]
        # pad back to `max_pc` dimensions with zeros before inverse_transform
        pad_width = ((0, 0), (0, max_pc - n_keep))
        low_dim_padded = np.pad(low_dim, pad_width, constant_values=0)
        recon_centered = pca.inverse_transform(low_dim_padded)
    else:
        recon_centered = pca.inverse_transform(low_dim)

    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # Blend the original MAGIC output with the PCA reconstruction
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# ----------------------------------------------------------------------
# 3. Linear blend with the original raw matrix (optional)
# ----------------------------------------------------------------------
def _blend_with_raw(
    raw: np.ndarray,
    denoised: np.ndarray,
    blend_weight: float = 0.2,
) -> np.ndarray:
    """
    ``blend_weight`` of the (raw) integer counts is added back to the
    denoised matrix.  This re‑introduces high‑confidence signal that may be
    over‑smoothed by diffusion/PCA.
    """
    if blend_weight <= 0.0:
        return denoised
    raw_f = raw.astype(np.float64)
    blended = (1.0 - blend_weight) * raw_f + blend_weight * denoised
    blended[blended < 0] = 0.0
    return blended


# ----------------------------------------------------------------------
# 4. Small‑value truncation (helps Poisson loss)
# ----------------------------------------------------------------------
def _zero_small_vals(X: np.ndarray, cutoff: float = 1.0) -> np.ndarray:
    """
    Set any expression value < ``cutoff`` to zero.
    """
    X = np.asarray(X, copy=True)
    X[X < cutoff] = 0.0
    return X


# ----------------------------------------------------------------------
# 5. Public API
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    solver: str = "approximate",
    # PCA post‑processing arguments
    pca_components: int = 60,
    pca_variance: Optional[float] = None,
    pca_weight: float = 0.5,
    # Blend with raw counts
    blend_raw: float = 0.2,
    # Truncate tiny expectations (Poisson‑friendly)
    low_expr_thresh: float = 1.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The function follows the “reverse‑normalisation” paradigm, adds a stronger
    low‑rank PCA smoothing step, blends a small fraction of the original raw
    counts back into the result and finally truncates values below 1 to zero.
    The output has the same shape as the input and can be fed directly to the
    provided ``evaluate_mse`` and ``evaluate_poisson`` helpers.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver
        Standard MAGIC hyper‑parameters (see the original implementation).
        The defaults have been tuned for the PBMC benchmark.
    pca_components : int, default 60
        Maximum number of principal components used for the optional PCA
        post‑processing step.
    pca_variance : float in (0, 1] or None, optional
        If given, keep the smallest number of PCs that explain at least this
        fraction of variance (overrides ``pca_components``).
    pca_weight : float in [0, 1], default 0.5
        Weight of the PCA‑reconstructed signal when blending with the MAGIC
        result.
    blend_raw : float in [0, 1], default 0.2
        Fraction of the original raw counts that is mixed back into the
        denoised matrix after all other steps.
    low_expr_thresh : float, default 1.0
        Values smaller than this after the full pipeline are set to zero.
        This improves the Poisson loss because tiny non‑zero expectations are
        heavily penalised.
    verbose : bool, default False
        Print progress information (currently only a few sanity prints).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the evaluation functions.
    """
    # ------------------------------------------------------------------
    # Stage 1 – classic MAGIC diffusion (reverse normalisation)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Running core MAGIC diffusion …")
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
    # Stage 2 – optional low‑rank PCA smoothing (helps log‑MSE)
    # ------------------------------------------------------------------
    if pca_weight > 0.0:
        if verbose:
            print("[magic_denoise] Applying PCA post‑processing …")
        denoised = _pca_smoothing(
            denoised,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=pca_weight,
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # Stage 3 – blend a small fraction of the raw counts back in
    # ------------------------------------------------------------------
    if blend_raw > 0.0:
        if verbose:
            print("[magic_denoise] Blending raw counts (weight={}) …".format(blend_raw))
        denoised = _blend_with_raw(
            raw=X,
            denoised=denoised,
            blend_weight=blend_raw,
        )

    # ------------------------------------------------------------------
    # Stage 4 – rescale each cell back to its original library size
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Restoring original library sizes …")
    original_lib = np.asarray(X, dtype=np.float64).sum(axis=1, keepdims=True)
    current_lib = denoised.sum(axis=1, keepdims=True)
    # avoid division by zero (unlikely, but guard)
    scale = np.where(current_lib > 0, original_lib / current_lib, 0.0)
    denoised = denoised * scale

    # ------------------------------------------------------------------
    # Stage 5 – truncate tiny expectations (Poisson‑friendly)
    # ------------------------------------------------------------------
    if low_expr_thresh > 0.0:
        if verbose:
            print("[magic_denoise] Zero‑thresholding values < {} …".format(low_expr_thresh))
        denoised = _zero_small_vals(denoised, cutoff=low_expr_thresh)

    # ------------------------------------------------------------------
    # Final safety checks
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
