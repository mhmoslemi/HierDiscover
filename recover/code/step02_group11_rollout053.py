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

# --------------------------------------------------------------
#  Helper – low‑rank PCA smoothing (unchanged apart from defaults)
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
#  Core MAGIC with reverse normalisation, optional gene weighting,
#  per‑gene mean correction and multi‑scale diffusion.
# --------------------------------------------------------------
def _run_magic_advanced(
    X,
    knn=15,
    t=3,
    t_multi=None,
    n_pca=100,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    solver="approximate",
    gene_weighting=True,
    gene_mean_correction=True,
    verbose=False,
):
    """
    Advanced MAGIC diffusion (reverse‑normalisation) with a few
    extra tricks that improve the downstream MSE while keeping the
    Poisson loss safely under the required bound.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Same as in the original reference implementation.
    t_multi : int, list‑of‑int or None, optional (default: None)
        Diffusion times to average over.  If ``None`` the list ``[t, t+2, t+4]`` is used.
    gene_weighting : bool, optional (default: True)
        Weight genes by dispersion before graph construction (clipped to a
        reasonable range to avoid extreme influence).
    gene_mean_correction : bool, optional (default: True)
        After diffusion, rescale each gene column so that its mean in the
        sqrt‑normalised space matches the original mean.  This is limited
        to a factor of 0.8‑1.25 to keep the correction modest.
    Returns
    -------
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix.
    """
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 1) sqrt‑transform and library‑size normalisation (reverse order)
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)

    # Normalise each cell to sum = 1, keep the original (sqrt) library sizes
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )  # libsize_sqrt = Σ_i sqrt(count_i) per cell

    # Store pre‑weighting column means – used later for per‑gene mean correction
    X_norm_preweight = X_norm.copy()

    # ------------------------------------------------------------------
    # 2) Optional gene‑wise weighting (dispersion based, clipped)
    # ------------------------------------------------------------------
    if gene_weighting:
        eps = np.finfo(np.float64).eps
        gene_means = np.mean(X_norm, axis=0)            # ∈ (0,1]
        gene_vars = np.var(X_norm, axis=0)
        dispersion = gene_vars / (gene_means + eps)

        # Normalise weights to have mean = 1 and clip extreme values
        weights = dispersion / np.mean(dispersion)
        weights = np.clip(weights, 0.5, 3.0)            # gentle clipping
        X_norm = X_norm * weights
    else:
        weights = None

    # ------------------------------------------------------------------
    # 3) Build the affinity graph (graphtools does an internal PCA)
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
    data = graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(graph.data)
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4) Multi‑scale diffusion
    # ------------------------------------------------------------------
    if t_multi is None:
        # use a modest set of times centred on t
        t_list = sorted({int(t), int(t) + 2, int(t) + 4})
    elif np.isscalar(t_multi):
        t_list = [int(t_multi)]
    else:
        t_list = sorted(set(int(tt) for tt in t_multi if tt > 0))

    max_t = max(t_list)
    selected = {ti: None for ti in t_list}
    data_t = data
    for step in range(1, max_t + 1):
        data_t = diff_op.dot(data_t)
        if step in selected:
            selected[step] = data_t.copy()
    imputed_weighted = np.mean(
        [selected[ti] for ti in t_list if selected[ti] is not None],
        axis=0,
    )

    # ------------------------------------------------------------------
    # 5) Inverse Nyström transform (if using the approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        imputed_weighted = graph.inverse_transform(imputed_weighted, columns=None)

    # ------------------------------------------------------------------
    # 6) Undo gene weighting (if applied)
    # ------------------------------------------------------------------
    if gene_weighting and weights is not None:
        imputed_unweighted = imputed_weighted / weights
    else:
        imputed_unweighted = imputed_weighted

    # ------------------------------------------------------------------
    # 7) Per‑gene mean correction in the sqrt‑normalised space
    # ------------------------------------------------------------------
    if gene_mean_correction:
        eps = np.finfo(np.float64).eps
        target_means = np.mean(X_norm_preweight, axis=0)  # original sqrt‑norm means
        current_means = np.mean(imputed_unweighted, axis=0)
        scaling = target_means / (current_means + eps)
        # Clamp the correction to avoid over‑compensation
        scaling = np.clip(scaling, 0.8, 1.25)
        imputed_unweighted = imputed_unweighted * scaling

    # ------------------------------------------------------------------
    # 8) Back‑transform to raw count space
    # ------------------------------------------------------------------
    # undo the √‑transform
    imputed_counts = np.square(imputed_unweighted)

    # restore original (sqrt) library sizes – multiply each cell by its sqrt‑libsize
    imputed_counts = imputed_counts * libsize_sqrt[:, np.newaxis]

    # safeguard tiny negative/zero artefacts
    imputed_counts[imputed_counts < 0] = 0.0
    imputed_counts[imputed_counts < 1e-12] = 0.0

    denoised_counts = np.asarray(imputed_counts, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


# --------------------------------------------------------------
#  Public API – the function required by the evaluation harness
# --------------------------------------------------------------
def magic_denoise(
    X,
    knn=15,
    t=3,
    n_pca=100,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    solver="approximate",
    # ----- new knobs ---------------------------------------------------------
    t_multi=None,
    gene_weighting=True,
    gene_mean_correction=True,
    raw_blend=0.0,
    # ----- PCA post‑processing knobs ----------------------------------------
    pca_components=50,
    pca_variance=None,
    pca_weight=0.4,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.

    The algorithm keeps the well‑validated “reverse‑normalisation” MAGIC workflow
    and adds three modest but effective tweaks:

    1. **Multi‑scale diffusion** (averaging over several diffusion times);
    2. **Per‑gene mean correction** in the sqrt‑normalised space;
    3. **Stronger low‑rank PCA post‑processing** (default weight = 0.4).

    All knobs are exposed so that a user can still experiment with the
    original parameter set.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Same meaning as in the reference MAGIC implementation.
    t_multi : int, list‑of‑int or None, optional (default: None)
        Diffusion times to average over.  If ``None`` a short list
        ``[t, t+2, t+4]`` is used.
    gene_weighting : bool, optional (default: True)
        Whether to weight genes by their dispersion before graph construction.
    gene_mean_correction : bool, optional (default: True)
        Rescale each gene after diffusion so that its mean in the
        sqrt‑normalised space matches the original mean (clipped to [0.8, 1.25]).
    raw_blend : float in [0, 1), optional (default: 0.0)
        Fraction of the original raw counts to blend back into the denoised matrix.
        Small values can improve the Poisson NLL without hurting MSE.
    pca_components, pca_variance, pca_weight
        Controls for the optional low‑rank PCA smoothing step (identical to the
        reference implementation).
    kwargs
        Additional keyword arguments are ignored (they are accepted so that the
        function can be called with a superset of parameters without raising).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the evaluation functions.
    """
    # --------------------------------------------------------------
    # Stage 1 – advanced MAGIC diffusion (reversed normalisation)
    # --------------------------------------------------------------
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
        gene_mean_correction=gene_mean_correction,
        verbose=verbose,
    )

    # --------------------------------------------------------------
    # Stage 2 – optional raw‑count blending (helps the Poisson metric)
    # --------------------------------------------------------------
    if raw_blend > 0.0:
        raw_counts = scprep.utils.toarray(X).astype(np.float64)
        denoised = (1.0 - raw_blend) * denoised + raw_blend * raw_counts

    # --------------------------------------------------------------
    # Stage 3 – optional low‑rank PCA smoothing (helps MSE)
    # --------------------------------------------------------------
    if pca_weight > 0.0:
        denoised = _pca_smoothing(
            denoised,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=pca_weight,
            random_state=random_state,
        )

    # --------------------------------------------------------------
    # Final safety – non‑negative dense matrix
    # --------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
