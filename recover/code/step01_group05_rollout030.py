# ----------------------------------------------------------------------
# Imports (all allowed libraries)
# ----------------------------------------------------------------------
import numpy as np
import graphtools
import scprep
import anndata
import sklearn
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state
from scipy import sparse

# ----------------------------------------------------------------------
# Helper – core MAGIC diffusion (unchanged, only tiny clean‑up)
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
    Core MAGIC diffusion with the “reverse‑normalisation’’ trick.
    Returns a dense ``np.ndarray`` with the same shape as ``X``.
    """
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 1) √‑transform and library‑size normalisation (reverse order!)
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)
    # each cell sums to 1, original library size is returned in ``libsize``
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 2) Build the neighbour graph (built‑in PCA)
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
        data = graph.data_nu                     # Nyström‑approximated data
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op  # Markov diffusion operator (row‑stochastic)

    # ------------------------------------------------------------------
    # 3) Diffusion (diff_op ** t) * data
    # ------------------------------------------------------------------
    data_imputed = data
    if t > 0:
        diffusion = diff_op
        for _ in range(t):
            data_imputed = diffusion.dot(data_imputed)

    # ------------------------------------------------------------------
    # 4) Back‑transform to original count space
    # ------------------------------------------------------------------
    if solver == "approximate":
        # map Nyström space back to the original space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # undo the √‑transform and restore the original library size
    data_imputed = np.square(data_imputed)
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    denoised_counts = np.asarray(data_imputed, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


# ----------------------------------------------------------------------
# Helper – low‑rank PCA post‑processing (unchanged)
# ----------------------------------------------------------------------
def _pca_smoothing(
    counts,
    pca_components=30,
    pca_variance=None,
    weight=0.3,
    random_state=None,
):
    """Low‑rank PCA smoothing on log1p‑transformed counts."""
    if weight <= 0.0:
        return counts
    rs = check_random_state(random_state)

    # log1p stabilises the variance
    log_counts = np.log1p(counts)

    # centre genes (columns) – required for PCA
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

    # number of PCs to keep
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

    # blend MAGIC + PCA reconstruction
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# ----------------------------------------------------------------------
# Helper – blend diffusion output with the original raw counts
# ----------------------------------------------------------------------
def _blend_with_original_counts(denoised_counts, raw_counts, beta=3.0):
    """
    Cell‑wise convex combination of the diffusion result with the raw
    count matrix.

    For each entry we use a weight ``w = raw / (raw + beta)``.
    Large original counts are kept (w≈1), while zeros stay untouched
    (w=0).  The blended matrix is finally re‑scaled so that every cell
    has the same library size as the original data.

    Parameters
    ----------
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
        Output of the diffusion step (already back‑transformed to counts).
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        The original integer count matrix.
    beta : float, default 3.0
        Controls how quickly the weight moves from 0 to 1.
        ``beta→0`` gives almost pure raw counts,
        ``beta→∞`` gives pure diffusion output.

    Returns
    -------
    blended : np.ndarray, shape (n_cells, n_genes)
        The blended count matrix, re‑scaled to the original library sizes.
    """
    raw = raw_counts.astype(np.float64)
    den = denoised_counts.astype(np.float64)

    # entry‑wise weight (0 for raw==0, →1 for very large raw)
    weight = raw / (raw + beta + np.finfo(np.float64).eps)

    blended = weight * raw + (1.0 - weight) * den

    # ------------------------------------------------------------------
    # Re‑scale each cell back to its original library size
    # ------------------------------------------------------------------
    libsize_orig = raw.sum(axis=1, keepdims=True)          # (n_cells, 1)
    libsize_blend = blended.sum(axis=1, keepdims=True)    # (n_cells, 1)

    # avoid division by zero – if a cell became completely zero we keep it zero
    scale = np.ones_like(libsize_orig)
    nonzero = libsize_blend.squeeze() > 0
    scale[nonzero] = libsize_orig[nonzero] / libsize_blend[nonzero]
    blended = blended * scale

    return blended


# ----------------------------------------------------------------------
# Main API – the improved denoiser
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn=5,
    t=3,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    solver="approximate",
    # ---- PCA post‑processing ----
    pca_components=30,
    pca_variance=None,
    pca_weight=0.3,
    # ---- blending with raw counts ----
    blend_beta=3.0,
    blend_enabled=True,
    # ---- misc ----
    verbose=False,
):
    """
    Denoise a raw scRNA‑seq count matrix.

    This implementation builds on the original “reverse‑normalisation’’
    MAGIC pipeline, adds an optional convex blend with the original raw
    counts (to preserve the information in highly expressed genes) and
    retains the optional low‑rank PCA smoothing step.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Same arguments as the reference MAGIC implementation.
    pca_components : int, optional (default 30)
        Maximum number of PCs for the optional PCA post‑processing.
    pca_variance : float in (0, 1], optional
        If set, keep the fewest PCs that explain the given fraction of
        variance (overrides ``pca_components``).
    pca_weight : float in [0, 1], default 0.3
        Weight of the PCA reconstruction when blending with the MAGIC
        result. ``0`` disables PCA smoothing.
    blend_beta : float, default 3.0
        Controls the strength of the raw‑count blend (see
        ``_blend_with_original_counts``). Higher values rely more on the
        diffusion result for low‑expressed genes.
    blend_enabled : bool, default True
        Switch the raw‑count blending on/off.
    verbose : bool, default False
        If True, prints a few progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the provided evaluation functions.
    """
    # ------------------------------------------------------------------
    # Step 0 – keep a copy of the raw counts for later blending
    # ------------------------------------------------------------------
    raw_counts = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # Step 1 – diffusion (reverse normalisation magic)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Running core MAGIC diffusion ...")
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
    # Step 2 – optional convex blend with the original raw counts
    # ------------------------------------------------------------------
    if blend_enabled:
        if verbose:
            print(
                f"[magic_denoise] Blending diffusion output with raw counts "
                f"(beta={blend_beta}) ..."
            )
        denoised = _blend_with_original_counts(denoised, raw_counts, beta=blend_beta)

    # ------------------------------------------------------------------
    # Step 3 – optional PCA smoothing (helps MSE)
    # ------------------------------------------------------------------
    if pca_weight > 0.0:
        if verbose:
            print(f"[magic_denoise] Applying PCA smoothing (weight={pca_weight}) ...")
        denoised = _pca_smoothing(
            denoised,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=pca_weight,
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # Final safety – enforce non‑negativity and standard dtype
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
