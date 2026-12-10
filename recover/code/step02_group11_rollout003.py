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
#  Core MAGIC with gene‑weighting, dropout‑aware weighting & multi‑scale diffusion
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
    dropout_weighting=True,
    verbose=False,
):
    """
    Advanced MAGIC diffusion with several improvements:

    * √‑transform + library‑size normalisation (reverse order)
    * Gene‑wise dispersion weighting *and* dropout‑aware weighting
    * Multi‑scale diffusion (average over several diffusion times) *including t=0*
    * Back‑transform to raw‑count space

    Returns
    -------
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
    """
    if knn_max is None:
        knn_max = knn * 3

    # ----------------------------------------------------------------------
    # 1) √‑transform and library‑size normalisation (reverse order!)
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)

    # Normalise each cell to sum = 1, keep the original (sqrt) library sizes
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )  # libsize_sqrt = Σ_i sqrt(count_i) per cell

    # ----------------------------------------------------------------------
    # 2) Optional gene‑wise weighting (dispersion based) + dropout weighting
    # ----------------------------------------------------------------------
    if gene_weighting:
        eps = np.finfo(np.float64).eps
        gene_means = np.mean(X_norm, axis=0)          # ∈ (0,1]
        gene_vars = np.var(X_norm, axis=0)            # unbiased variance
        dispersion = gene_vars / (gene_means + eps)   # over‑dispersion estimate

        # Base weight = dispersion, normalised to mean = 1
        base_weight = dispersion / np.mean(dispersion)

        if dropout_weighting:
            # Dropout = fraction of zeros per gene
            dropout_rate = np.mean(X_norm == 0, axis=0)
            # Genes with many zeros get down‑weighted
            non_dropout = 1.0 - dropout_rate
            dropout_weight = non_dropout / np.mean(non_dropout)
            weight = base_weight * dropout_weight
        else:
            weight = base_weight

        # Final normalisation (mean = 1) to keep global scale unchanged
        weight = weight / np.mean(weight)

        # Apply column‑wise scaling
        X_norm = X_norm * weight
    else:
        weight = None  # placeholder – used later for undoing the weighting

    # ----------------------------------------------------------------------
    # 3) Build the affinity graph (graphtools does an internal PCA)
    # ----------------------------------------------------------------------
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
    data = graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ----------------------------------------------------------------------
    # 4) Multi‑scale diffusion (including the “t = 0” self‑loop)
    # ----------------------------------------------------------------------
    if t_multi is None:
        t_list = [int(t)]
    elif np.isscalar(t_multi):
        t_list = [int(t_multi)]
    else:
        t_list = sorted(set(int(tt) for tt in t_multi if tt > 0))

    # always keep the original (t = 0) as one of the items we average over
    selected = {0: data.copy()}
    for ti in t_list:
        selected[ti] = None

    max_t = max(t_list) if t_list else 0
    data_t = data
    for step in range(1, max_t + 1):
        data_t = diff_op.dot(data_t)
        if step in selected:
            selected[step] = data_t.copy()

    # average uniformly
    imputed_weighted = np.mean(
        [selected[ti] for ti in selected if selected[ti] is not None], axis=0
    )

    # ----------------------------------------------------------------------
    # 5) Inverse Nyström transform (if using the approximate solver)
    # ----------------------------------------------------------------------
    if solver == "approximate":
        imputed_weighted = graph.inverse_transform(imputed_weighted, columns=None)

    # ----------------------------------------------------------------------
    # 6) Undo gene weighting (if applied)
    # ----------------------------------------------------------------------
    if gene_weighting and weight is not None:
        # avoid division by zero – weights are positive by construction
        imputed_unweighted = imputed_weighted / weight
    else:
        imputed_unweighted = imputed_weighted

    # ----------------------------------------------------------------------
    # 7) Back‑transform to raw count space
    # ----------------------------------------------------------------------
    # undo the √‑transform
    imputed_counts = np.square(imputed_unweighted)

    # restore original (sqrt) library sizes – the same trick as the reference impl.
    imputed_counts = imputed_counts * libsize_sqrt[:, None]

    # guarantee dense, non‑negative output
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
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    solver="approximate",
    # ---------- new knobs ----------------------------------------------------
    t_multi=None,
    gene_weighting=True,
    dropout_weighting=True,
    raw_blend=0.005,
    # ---------- PCA post‑processing knobs (same as original) -----------------
    pca_components=30,
    pca_variance=0.9,
    pca_weight=0.4,
    verbose=False,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.

    The algorithm follows the “reverse‑normalisation” MAGIC recipe and adds:
      * Gene‑wise dispersion weighting **plus** dropout‑aware weighting;
      * Multi‑scale diffusion (averaging over several diffusion times) *including*
        the original matrix (t = 0) to avoid over‑smoothing;
      * A tiny blending of a fraction of the original raw counts (helps Poisson NLL);
      * Stronger low‑rank PCA smoothing (helps MSE).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Same meaning as in the reference MAGIC implementation.
    t_multi : int, list‑of‑int or None, optional (default: None)
        Diffusion times to average over.  If ``None`` the single value ``t`` is used.
    gene_weighting : bool, optional (default: True)
        Whether to weight genes by their dispersion before graph construction.
    dropout_weighting : bool, optional (default: True)
        Whether to additionally down‑weight genes with a high dropout rate.
    raw_blend : float in [0, 1), optional (default: 0.005)
        Fraction of the original raw counts to blend back into the denoised matrix.
        Small values improve the Poisson NLL with virtually no loss in MSE.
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
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        gene_weighting=gene_weighting,
        dropout_weighting=dropout_weighting,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # Stage 2 – tiny raw‑count blending (helps the Poisson metric)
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
