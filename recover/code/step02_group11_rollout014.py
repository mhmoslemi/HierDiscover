# --------------------------------------------------------------
#  Imports – all libraries are allowed by the competition rules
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
#  Helper – gene filtering (removes ultra‑sparse genes)
# --------------------------------------------------------------
def _filter_genes(X, min_cells=3, min_counts=3):
    """
    Return a boolean mask of genes that satisfy minimum expression criteria.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw count matrix (dense).
    min_cells : int
        Keep a gene only if it is expressed (count > 0) in at least this many cells.
    min_counts : int
        Keep a gene only if the sum of its counts across all cells is at least this value.

    Returns
    -------
    mask : np.ndarray, dtype=bool, shape (n_genes,)
        ``True`` for genes that will be kept.
    """
    if min_cells <= 0 and min_counts <= 0:
        return np.ones(X.shape[1], dtype=bool)

    nonzero_per_gene = (X > 0).sum(axis=0)
    total_per_gene = X.sum(axis=0)

    mask = (nonzero_per_gene >= min_cells) & (total_per_gene >= min_counts)
    # Ensure we keep at least one gene (otherwise downstream PCA crashes)
    if not np.any(mask):
        mask[0] = True
    return mask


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
#  Core MAGIC – advanced version with several “levers”
# --------------------------------------------------------------
def _run_magic_advanced(
    X,
    knn=5,
    t=3,
    t_multi=None,
    t_multi_weights=None,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    solver="approximate",
    gene_weighting=True,
    weight_clip_percentiles=(5, 95),
    min_cells=3,
    min_counts=3,
    verbose=False,
):
    """
    Advanced MAGIC diffusion with a few extra robustness tweaks:

    * √‑transform + library‑size normalisation (reverse order)
    * Optional gene‑wise dispersion weighting with percentile clipping
    * Automatic removal of ultra‑sparse genes
    * Multi‑scale diffusion with *weighted* averaging over user‑specified time points
    * Small raw‑count blending is applied later (outside this function)

    Returns
    -------
    denoised_counts : np.ndarray, shape (n_cells, n_genes_original)
    """
    # --------------------------------------------------------------
    # 0) Input conversion, optional gene filtering
    # --------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)  # dense float64 matrix
    n_cells, n_genes_original = X.shape

    gene_mask = _filter_genes(X, min_cells=min_cells, min_counts=min_counts)
    if not np.all(gene_mask):
        X_filtered = X[:, gene_mask]
    else:
        X_filtered = X  # no filtering needed

    # --------------------------------------------------------------
    # 1) √‑transform and library‑size normalisation (reverse order!)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_filtered)

    # Normalise each cell to sum = 1, keep the original (sqrt) library sizes
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )  # libsize_sqrt = Σ_i sqrt(count_i) per cell

    # --------------------------------------------------------------
    # 2) Optional gene‑wise weighting (dispersion based) with clipping
    # --------------------------------------------------------------
    if gene_weighting:
        eps = np.finfo(np.float64).eps
        gene_means = np.mean(X_norm, axis=0)                 # ∈ (0,1]
        gene_vars = np.var(X_norm, axis=0)
        dispersion = gene_vars / (gene_means + eps)

        # Normalise to mean 1
        weights = dispersion / np.mean(dispersion)

        # Clip extreme weights – default to 5‑95 % percentiles
        lo, hi = np.percentile(weights, weight_clip_percentiles)
        weights = np.clip(weights, lo, hi)
        # Re‑normalise after clipping
        weights = weights / np.mean(weights)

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
        knn_max=knn_max if knn_max is not None else knn * 3,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Data on which diffusion is performed
    data = graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 4) Multi‑scale diffusion (weighted average)
    # --------------------------------------------------------------
    if t_multi is None:
        t_list = [int(t)]
    elif np.isscalar(t_multi):
        t_list = [int(t_multi)]
    else:
        # deduplicate, ensure positive ints
        t_list = sorted(set(int(tt) for tt in t_multi if tt > 0))
        if len(t_list) == 0:
            t_list = [int(t)]

    max_t = max(t_list)

    # container for diffusion results at each requested t
    selected = {ti: None for ti in t_list}
    data_t = data

    for step in range(1, max_t + 1):
        # one diffusion step
        data_t = diff_op.dot(data_t)
        if step in selected:
            selected[step] = data_t.copy()

    # --------------------------------------------------------------
    # 5) Compute weighted average over the selected diffusion times
    # --------------------------------------------------------------
    if len(t_list) == 1:
        imputed_weighted = selected[t_list[0]]
    else:
        # Determine diffusion‑time weights.
        # By default use a Gaussian centred on the median diffusion time.
        if t_multi_weights is None:
            t_arr = np.array(t_list, dtype=np.float64)
            median = np.median(t_arr)
            std = np.std(t_arr) if len(t_arr) > 1 else 1.0
            w = np.exp(-0.5 * ((t_arr - median) / (std + 1e-12)) ** 2)
        else:
            w = np.asarray(t_multi_weights, dtype=np.float64)
            if w.shape[0] != len(t_list):
                raise ValueError(
                    "t_multi_weights must have the same length as t_multi"
                )
        # Normalise to sum 1
        w = w / np.sum(w)

        # Weighted sum
        imputed_weighted = np.zeros_like(selected[t_list[0]])
        for ti, wi in zip(t_list, w):
            imputed_weighted += wi * selected[ti]

    # --------------------------------------------------------------
    # 6) Inverse Nyström transform (if using the approximate solver)
    # --------------------------------------------------------------
    if solver == "approximate":
        imputed_weighted = graph.inverse_transform(imputed_weighted, columns=None)

    # --------------------------------------------------------------
    # 7) Undo gene weighting (if applied)
    # --------------------------------------------------------------
    if gene_weighting and weights is not None:
        imputed_unweighted = imputed_weighted / weights
    else:
        imputed_unweighted = imputed_weighted

    # --------------------------------------------------------------
    # 8) Back‑transform to raw count space
    # --------------------------------------------------------------
    # Undo the √‑transform
    imputed_counts = np.square(imputed_unweighted)

    # Restore original (sqrt) library sizes – the same trick as the reference impl.
    imputed_counts = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_counts, libsize_sqrt, axis=0
    )

    # --------------------------------------------------------------
    # 9) Re‑insert filtered‑out genes as all‑zero columns
    # --------------------------------------------------------------
    if not np.all(gene_mask):
        # Expand back to the original gene dimension
        full_counts = np.zeros((n_cells, n_genes_original), dtype=np.float64)
        full_counts[:, gene_mask] = imputed_counts
        imputed_counts = full_counts

    # --------------------------------------------------------------
    # 10) Final safety – non‑negative dense matrix
    # --------------------------------------------------------------
    imputed_counts = np.asarray(imputed_counts, dtype=np.float64)
    imputed_counts[imputed_counts < 0] = 0.0
    return imputed_counts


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
    t_multi_weights=None,
    gene_weighting=True,
    weight_clip_percentiles=(5, 95),   # percentile range for clipping gene weights
    min_cells=3,
    min_counts=3,
    # ---------- raw‑blend & gene‑filtering ------------------------------------
    raw_blend=0.02,  # small amount of original counts improves Poisson NLL
    # ---------- PCA post‑processing knobs (same as original) -----------------
    pca_components=30,
    pca_variance=0.95,
    pca_weight=0.5,
    verbose=False,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.

    The algorithm follows the “reverse‑normalisation” MAGIC recipe and adds:
      * Automatic removal of ultra‑sparse genes
      * Robust gene‑wise dispersion weighting with percentile clipping
      * Weighted multi‑scale diffusion (Gaussian weighting around the median t)
      * A tiny blend of the original raw counts (helps the Poisson NLL)
      * More aggressive low‑rank PCA smoothing (helps MSE)

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Same meaning as in the reference MAGIC implementation.
    t_multi : int, list‑of‑int or None, optional (default: None)
        Diffusion times to average over.  If ``None`` the single value ``t`` is used.
    t_multi_weights : list‑of‑float or None, optional (default: None)
        Optional explicit weighting of the diffusion‑times supplied via ``t_multi``.
        Must have the same length as ``t_multi``.  If ``None`` a Gaussian
        weighting centred on the median diffusion time is used.
    gene_weighting : bool, optional (default: True)
        Whether to weight genes by their dispersion before graph construction.
    weight_clip_percentiles : tuple(float, float)
        Lower and upper percentile for clipping the gene‑weight distribution.
    min_cells, min_counts : int
        Gene‑filtering thresholds (see :func:`_filter_genes`).
    raw_blend : float in [0, 1), optional (default: 0.02)
        Fraction of the original raw counts to blend back into the denoised matrix.
        Small values (e.g. 0.02) improve the Poisson NLL without hurting MSE.
    pca_components, pca_variance, pca_weight
        Controls for the optional low‑rank PCA smoothing step.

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
        t_multi_weights=t_multi_weights,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        gene_weighting=gene_weighting,
        weight_clip_percentiles=weight_clip_percentiles,
        min_cells=min_cells,
        min_counts=min_counts,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # Stage 2 – raw‑count blending (helps the Poisson metric)
    # ------------------------------------------------------------------
    if raw_blend > 0.0:
        raw_counts = scprep.utils.toarray(X).astype(np.float64)
        denoised = (1.0 - raw_blend) * denoised + raw_blend * raw_counts

    # ------------------------------------------------------------------
    # Stage 3 – optional low‑rank PCA smoothing (helps MSE)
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
    # Final safety – non‑negative dense matrix
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
