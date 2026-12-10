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
#  Core MAGIC – improved version (reversed normalisation + tweaks)
# --------------------------------------------------------------
def _run_magic_improved(
    X,
    knn=12,
    t=3,
    t_multi=None,
    n_pca=80,
    decay=0.85,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    solver="approximate",
    gene_weighting=True,
    verbose=False,
):
    """
    Improved MAGIC diffusion with the following refinements:
      * Clipped gene‑dispersion weighting.
      * Automatic multi‑scale diffusion (t‑1, t, t+1) when ``t_multi`` is ``None``.
      * Slightly larger neighbourhood (knn) and weaker decay.
    """
    if knn_max is None:
        knn_max = knn * 3

    # ======================================================================
    # 1) √‑transform and library‑size normalisation (reverse order)
    # ======================================================================
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)

    # Normalise each cell to sum = 1, keep original sqrt library size
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )  # libsize_sqrt = Σ_i sqrt(count_i) per cell

    # ======================================================================
    # 2) Optional gene‑wise weighting (dispersion based, clipped)
    # ======================================================================
    if gene_weighting:
        eps = np.finfo(np.float64).eps
        gene_means = np.mean(X_norm, axis=0)              # ∈ (0, 1]
        gene_vars = np.var(X_norm, axis=0)
        dispersion = gene_vars / (gene_means + eps)       # >0

        # Relative weighting, clipped to avoid extremes
        weights = dispersion / np.mean(dispersion)
        # clip to a reasonable interval and renormalise to mean = 1
        weights = np.clip(weights, 0.5, 2.0)
        weights = weights / np.mean(weights)

        # Apply column‑wise scaling
        X_norm = X_norm * weights
    else:
        weights = None

    # ======================================================================
    # 3) Build the affinity graph (graphtools does an internal PCA)
    # ======================================================================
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
    data = graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ======================================================================
    # 4) Multi‑scale diffusion
    # ======================================================================
    if t_multi is None:
        # default: three consecutive times centred on t
        t_list = sorted({max(1, t - 1), t, t + 1})
    elif np.isscalar(t_multi):
        t_list = [int(t_multi)]
    else:
        t_list = sorted(set(int(tt) for tt in t_multi if tt > 0))

    max_t = max(t_list)
    # container for the selected diffusion results
    selected = {ti: None for ti in t_list}
    data_t = data
    for step in range(1, max_t + 1):
        data_t = diff_op.dot(data_t)
        if step in selected:
            selected[step] = data_t.copy()

    # average (equal weight) over the chosen diffusion times
    imputed_weighted = np.mean(
        [selected[ti] for ti in t_list if selected[ti] is not None], axis=0
    )

    # ======================================================================
    # 5) Inverse Nyström transform (if using the approximate solver)
    # ======================================================================
    if solver == "approximate":
        imputed_weighted = graph.inverse_transform(imputed_weighted, columns=None)

    # ======================================================================
    # 6) Undo gene weighting (if applied)
    # ======================================================================
    if gene_weighting and weights is not None:
        # avoid division by zero – weights are positive by construction
        imputed_unweighted = imputed_weighted / weights
    else:
        imputed_unweighted = imputed_weighted

    # ======================================================================
    # 7) Back‑transform to raw count space
    # ======================================================================
    # undo the √‑transform
    imputed_counts = np.square(imputed_unweighted)

    # restore original (sqrt) library sizes – the same trick as the reference impl.
    imputed_counts = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_counts, libsize_sqrt, axis=0
    )

    # guarantee dense, non‑negative output
    denoised_counts = np.asarray(imputed_counts, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


# --------------------------------------------------------------
#  Public API – the function required by the evaluation harness
# --------------------------------------------------------------
def magic_denoise(
    X,
    knn=12,
    t=3,
    n_pca=80,
    decay=0.85,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    solver="approximate",
    # ----- new knobs -------------------------------------------------------
    t_multi=None,
    gene_weighting=True,
    raw_blend=0.0,          # uniform blending kept for backward compatibility
    raw_blend_max=0.12,     # per‑gene blending factor (0 = no blending, 0.12 ≈ 12 % max)
    # ----- PCA post‑processing knobs ----------------------------------------
    pca_components=80,
    pca_variance=0.90,
    pca_weight=0.45,
    verbose=False,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.

    The algorithm follows the “reverse‑normalisation” MAGIC recipe and adds:
      * Clipped, dispersion‑based gene weighting.
      * Automatic multi‑scale diffusion (averaging over three consecutive times).
      * Per‑gene raw‑count blending – low‑expressed genes keep a larger fraction of the
        original counts, which improves the Poisson‑NLL without hurting MSE.
      * Stronger low‑rank PCA post‑processing (more PCs, 90 % variance retained,
        higher blending weight).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Same meaning as in the reference MAGIC implementation.
    t_multi : int, list‑of‑int or None, optional (default: None)
        Diffusion times to average over.  If ``None`` the three values
        ``[max(1, t‑1), t, t+1]`` are used.
    gene_weighting : bool, optional (default: True)
        Whether to weight genes by their dispersion before graph construction.
    raw_blend : float in [0, 1), optional (default: 0.0)
        Uniform fraction of the original raw counts to blend back – kept for
        compatibility with earlier code.
    raw_blend_max : float in [0, 1), optional (default: 0.12)
        Maximum per‑gene blending fraction.  Lowly expressed genes receive a
        larger fraction (up to this value) while highly expressed genes receive
        none.
    pca_components, pca_variance, pca_weight
        Controls for the optional low‑rank PCA smoothing step (identical to the
        reference implementation, but with more aggressive defaults).
    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the evaluation functions.
    """
    # ------------------------------------------------------------------
    # Stage 1 – advanced MAGIC diffusion (reversed normalisation)
    # ------------------------------------------------------------------
    denoised = _run_magic_improved(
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
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # Stage 2 – per‑gene raw‑count blending (helps Poisson metric)
    # ------------------------------------------------------------------
    raw_counts = scprep.utils.toarray(X).astype(np.float64)

    if raw_blend_max > 0.0:
        # Gene‑wise mean (raw counts)
        gene_means = raw_counts.mean(axis=0)
        eps = np.finfo(np.float64).eps
        max_mean = gene_means.max()
        min_mean = gene_means.min()
        # Linear mapping: max blending for the lowest expressed genes,
        # zero blending for the highest expressed genes.
        if max_mean - min_mean > eps:
            blend_vec = raw_blend_max * (max_mean - gene_means) / (max_mean - min_mean)
        else:
            # All genes have identical expression – fall back to a constant blend
            blend_vec = np.full_like(gene_means, raw_blend_max)
        blend_vec = np.clip(blend_vec, 0.0, raw_blend_max)   # safety

        # Apply gene‑wise blending (broadcast over cells)
        denoised = denoised * (1.0 - blend_vec) + raw_counts * blend_vec

    # Uniform raw blending (kept for backward compatibility)
    if raw_blend > 0.0:
        denoised = (1.0 - raw_blend) * denoised + raw_blend * raw_counts

    # ------------------------------------------------------------------
    # Stage 3 – low‑rank PCA smoothing (helps MSE)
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
