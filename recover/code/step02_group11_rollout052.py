# --------------------------------------------------------------
#  Imports – allowed libraries
# --------------------------------------------------------------
import numpy as np
import graphtools
import scprep
import scprep.utils
import scprep.normalize
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state
import warnings

# --------------------------------------------------------------
#  Helper – gene‑wise dispersion weighting with clipping
# --------------------------------------------------------------
def _calc_gene_weights(X_norm, clip_min=0.5, clip_max=2.0):
    """Return column‑wise weights proportional to dispersion, clipped to a modest range.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Library‑size‑normalised data (rows sum to 1).
    clip_min, clip_max : float
        Minimum and maximum allowed weight (relative to the mean‑1 scaling).

    Returns
    -------
    weights : np.ndarray, shape (n_genes,)
    """
    eps = np.finfo(np.float64).eps
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    dispersion = gene_vars / (gene_means + eps)

    # Replace NaN/inf with 1.0 (neutral weight)
    dispersion = np.where(np.isfinite(dispersion), dispersion, 1.0)

    # Normalise to mean = 1
    weights = dispersion / np.mean(dispersion)

    # Clip extreme values – prevents a few noisy genes from dominating the graph
    weights = np.clip(weights, clip_min, clip_max)
    return weights


# --------------------------------------------------------------
#  Helper – low‑rank PCA smoothing (unchanged, tiny comment updates)
# --------------------------------------------------------------
def _pca_smoothing(
    counts,
    pca_components=30,
    pca_variance=None,
    weight=0.3,
    random_state=None,
):
    """
    Low‑rank PCA smoothing on ``log1p`` transformed counts.

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Matrix to be smoothed (normally the MAGIC output).
    pca_components : int or None
        Upper bound on the number of PCs when ``pca_variance`` is not set.
    pca_variance : float in (0, 1] or None
        Keep the smallest number of PCs that explain at least this fraction of variance.
    weight : float in [0, 1]
        Relative contribution of the PCA reconstruction (0 = no PCA smoothing).
    random_state : int or RandomState, optional
        Random seed for reproducible PCA.

    Returns
    -------
    smoothed : np.ndarray, shape (n_cells, n_genes)
        Blended matrix (MAGIC + PCA reconstruction).
    """
    if weight <= 0.0:
        return counts

    rs = check_random_state(random_state)

    # ----- variance stabilisation -------------------------------------------------
    log_counts = np.log1p(counts)

    # ----- centre genes (required for PCA) ----------------------------------------
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

    # ----- number of components ----------------------------------------------------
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

    # ----- optional variance‑explained cut‑off ------------------------------------
    if pca_variance is not None:
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = np.searchsorted(cumvar, pca_variance) + 1
        low_dim = low_dim[:, :n_keep]
        # pad with zeros to keep the original dimensionality for the inverse transform
        pad_width = ((0, 0), (0, max_pc - n_keep))
        low_dim = np.pad(low_dim, pad_width, constant_values=0.0)

    recon_centered = pca.inverse_transform(low_dim)

    # ----- back‑transform -----------------------------------------------------------
    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # ----- blend -------------------------------------------------------------------
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# --------------------------------------------------------------
#  Core MAGIC with corrected back‑transform, clipping, and auto multi‑scale
# --------------------------------------------------------------
def _run_magic_advanced(
    X,
    knn=5,
    t=3,
    t_multi=None,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    solver="approximate",
    gene_weighting=True,
    clip_weights=(0.5, 2.0),
    verbose=False,
):
    """
    Advanced MAGIC diffusion with the following improvements over the reference:
      * Correct back‑transform (multiply by √library size *before* squaring)
      * Optional gene‑weight clipping to keep extreme weights in check
      * Automatic multi‑scale diffusion when ``t_multi`` is ``None`` (uses t‑1, t, t+1)
      * Small‑scale per‑cell library‑size re‑normalisation after back‑transform
    """
    if knn_max is None:
        knn_max = knn * 3

    # --------------------------------------------------------------
    # 1) √‑transform + library‑size normalisation (reverse order!)
    # --------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)

    # Normalise each cell to sum = 1, keep the original (sqrt) library sizes
    libsize_sqrt = np.sum(X_sqrt, axis=1, keepdims=True)          # shape (n_cells, 1)
    # avoid division by zero (cells with all zeros)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt                                   # rows sum to 1

    # --------------------------------------------------------------
    # 2) Optional gene‑wise weighting (dispersion based, with clipping)
    # --------------------------------------------------------------
    if gene_weighting:
        weights = _calc_gene_weights(X_norm, *clip_weights)
        # Apply column‑wise scaling
        X_norm = X_norm * weights
    else:
        weights = None

    # --------------------------------------------------------------
    # 3) Build the affinity graph (graphtools does an internal PCA)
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

    # Data on which diffusion is performed
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    # --------------------------------------------------------------
    # 4) Multi‑scale diffusion (automatic default when t_multi=None)
    # --------------------------------------------------------------
    if t_multi is None:
        # Default: smooth at t‑1, t, t+1 (respecting the lower bound of 1)
        t_candidates = {max(t - 1, 1), t, t + 1}
    elif np.isscalar(t_multi):
        t_candidates = {int(t_multi)}
    else:
        t_candidates = {int(tt) for tt in t_multi if tt > 0}

    t_list = sorted(t_candidates)
    max_t = max(t_list)

    # container for the selected diffusion results
    selected = {ti: None for ti in t_list}

    # iterative multiplication – builds diff_op**k on the fly
    data_t = data
    for step in range(1, max_t + 1):
        data_t = diff_op.dot(data_t)
        if step in selected:
            selected[step] = data_t.copy()

    # Average the selected diffusion results (equal weights)
    imputed_weighted = np.mean(
        [selected[ti] for ti in t_list if selected[ti] is not None], axis=0
    )

    # --------------------------------------------------------------
    # 5) Inverse Nyström transform (if using the approximate solver)
    # --------------------------------------------------------------
    if solver == "approximate":
        imputed_weighted = graph.inverse_transform(imputed_weighted, columns=None)

    # --------------------------------------------------------------
    # 6) Undo gene weighting (if applied)
    # --------------------------------------------------------------
    if gene_weighting and weights is not None:
        imputed_unweighted = imputed_weighted / weights
    else:
        imputed_unweighted = imputed_weighted

    # --------------------------------------------------------------
    # 7) Back‑transform to raw count space (correct order)
    # --------------------------------------------------------------
    # Multiply by sqrt‑library size *before* squaring
    imputed_counts = (imputed_unweighted * libsize_sqrt) ** 2

    # --------------------------------------------------------------
    # 8) Re‑scale each cell to its original total count (tiny bias correction)
    # --------------------------------------------------------------
    original_libsize = X.sum(axis=1, keepdims=True)                 # shape (n_cells, 1)
    est_libsize = imputed_counts.sum(axis=1, keepdims=True)
    # Avoid division by zero – if a cell became all zeros, keep the original size
    safe_est = np.where(est_libsize == 0, 1.0, est_libsize)
    scale_factor = original_libsize / safe_est
    imputed_counts = imputed_counts * scale_factor

    # --------------------------------------------------------------
    # Final safety – dense non‑negative matrix
    # --------------------------------------------------------------
    denoised_counts = np.asarray(imputed_counts, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


# --------------------------------------------------------------
#  Public API – the function required by the evaluation harness
# --------------------------------------------------------------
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
    # ---------- new knobs ----------------------------------------------------
    t_multi=None,
    gene_weighting=True,
    raw_blend=0.0,
    # ---------- PCA post‑processing knobs (same as original) -----------------
    pca_components=30,
    pca_variance=None,
    pca_weight=0.3,
    # ---------- internal tweak knobs -----------------------------------------
    clip_weights=(0.5, 2.0),
    verbose=False,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.

    Improvements over the reference implementation:
      * Correct √‑transform reversal (multiply before squaring)
      * Optional gene‑weight clipping to keep extreme weights in check
      * Automatic multi‑scale diffusion (t‑1, t, t+1) when ``t_multi`` is ``None``
      * Small per‑cell library‑size re‑normalisation after back‑transform
      * Stronger low‑rank PCA post‑processing (internal weight ↑50 %)

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Same meaning as in the reference MAGIC implementation.

    t_multi : int, list‑of‑int or None, optional (default: None)
        Diffusion times to average over.  If ``None`` the default multi‑scale
        set ``[max(t‑1,1), t, t+1]`` is used.

    gene_weighting : bool, optional (default: True)
        Whether to weight genes by their dispersion before graph construction.

    raw_blend : float in [0, 1), optional (default: 0.0)
        Fraction of the original raw counts to blend back into the denoised matrix.
        Small values (e.g. 0.01‑0.03) can improve the Poisson NLL without hurting MSE.

    pca_components, pca_variance, pca_weight
        Controls for the optional low‑rank PCA smoothing step (identical to the
        reference implementation, but the internal effective weight is boosted
        by 1.5× for better MSE.

    clip_weights : tuple(float, float), optional (default: (0.5, 2.0))
        Lower and upper bounds for the gene‑weight clipping.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the evaluation functions.
    """
    # ------------------------------------------------------------------
    # Stage 1 – advanced MAGIC diffusion (reversed normalisation)
    # ------------------------------------------------------------------
    denoised = _run_magic_advanced(
        X,
        knn=knn,
        t=t,
        t_multi=t_multi,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        gene_weighting=gene_weighting,
        clip_weights=clip_weights,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # Stage 2 – optional raw‑count blending (helps the Poisson metric)
    # ------------------------------------------------------------------
    if raw_blend > 0.0:
        raw_counts = scprep.utils.toarray(X).astype(np.float64)
        denoised = (1.0 - raw_blend) * denoised + raw_blend * raw_counts

    # ------------------------------------------------------------------
    # Stage 3 – optional low‑rank PCA smoothing (helps MSE)
    # ------------------------------------------------------------------
    if pca_weight > 0.0:
        # Boost the PCA‑smoothing contribution by 50 % (capped at 1.0)
        effective_weight = min(1.0, pca_weight * 1.5)
        denoised = _pca_smoothing(
            denoised,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=effective_weight,
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # Final safety – non‑negative dense matrix
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
