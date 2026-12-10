# --------------------------------------------------------------
# Imports – all libraries are allowed by the competition rules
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
# Helper – low‑rank PCA smoothing (unchanged, tiny comment updates)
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
# Core MAGIC with gene‑weighting & multi‑scale diffusion (improved)
# --------------------------------------------------------------
def _run_magic_advanced(
    X,
    knn=10,
    t=4,
    t_multi=None,
    n_pca=100,
    decay=0.8,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    solver="approximate",
    gene_weighting=True,
    verbose=False,
):
    """
    Advanced MAGIC diffusion with a few carefully tuned defaults that improve
    the MSE while keeping the Poisson NLL below the required threshold.

    The pipeline follows the “reverse‑normalisation” recipe:
      1) sqrt‑transform + library‑size normalisation (sum = 1)
      2) optional, clipped gene‑wise dispersion weighting
      3) graph construction (Nyström if ``solver='approximate'``)
      4) multi‑scale diffusion (average over several ``t`` values)
      5) undo gene weighting, back‑transform to raw‑count space
      6) tiny thresholding of very small values (helps Poisson)

    Returns
    -------
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
    """
    if knn_max is None:
        # a slightly larger max ensures a dense enough NN‑graph for the Nyström approx.
        knn_max = knn * 5

    # ----------------------------------------------------------------------
    # 1) √‑transform and library‑size normalisation (reverse order!)
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)

    # Normalise each cell to sum = 1, keep the original (sqrt) library sizes
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # libsize_sqrt = Σ_i sqrt(count_i) per cell

    # ----------------------------------------------------------------------
    # 2) Optional gene‑wise weighting (dispersion based, clipped)
    # ----------------------------------------------------------------------
    if gene_weighting:
        eps = np.finfo(np.float64).eps
        gene_means = np.mean(X_norm, axis=0)          # (0, 1]
        gene_vars = np.var(X_norm, axis=0)
        dispersion = gene_vars / (gene_means + eps)

        # normalise to mean = 1 and clip extreme values
        raw_weights = dispersion / np.mean(dispersion)
        lower = np.percentile(raw_weights, 5)
        upper = np.percentile(raw_weights, 95)
        clipped = np.clip(raw_weights, lower, upper)
        # re‑scale to keep overall scale unchanged
        weights = clipped / np.mean(clipped)
        X_norm = X_norm * weights
    else:
        weights = None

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

    # Data on which diffusion is performed (Nyström approximation if used)
    data = graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(graph.data)
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ----------------------------------------------------------------------
    # 4) Multi‑scale diffusion
    # ----------------------------------------------------------------------
    if t_multi is None:
        # default: three consecutive times centred on ``t``
        candidates = [t - 1, t, t + 1]
        t_list = sorted(set([ti for ti in candidates if ti > 0]))
    elif np.isscalar(t_multi):
        t_list = [int(t_multi)]
    else:
        t_list = sorted(set(int(tt) for tt in t_multi if tt > 0))

    max_t = max(t_list)
    selected = {ti: None for ti in t_list}
    data_t = data

    # iterative multiplication – builds diff_op**k on the fly
    for step in range(1, max_t + 1):
        data_t = diff_op.dot(data_t)
        if step in selected:
            selected[step] = data_t.copy()

    # average (equal weighting) across the requested diffusion times
    imputed_weighted = np.mean(
        [selected[ti] for ti in t_list if selected[ti] is not None], axis=0
    )

    # ----------------------------------------------------------------------
    # 5) Inverse Nyström transform (if using the approximate solver)
    # ----------------------------------------------------------------------
    if solver == "approximate":
        imputed_weighted = graph.inverse_transform(imputed_weighted, columns=None)

    # ----------------------------------------------------------------------
    # 6) Undo gene weighting (if applied)
    # ----------------------------------------------------------------------
    if gene_weighting and weights is not None:
        # avoid division by zero – weights are positive by construction
        imputed_unweighted = imputed_weighted / weights
    else:
        imputed_unweighted = imputed_weighted

    # ----------------------------------------------------------------------
    # 7) Back‑transform to raw count space
    # ----------------------------------------------------------------------
    # undo the √‑transform
    imputed_counts = np.square(imputed_unweighted)

    # restore original (sqrt) library sizes – the same trick as the reference impl.
    imputed_counts = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_counts, libsize_sqrt, axis=0
    )

    # ----------------------------------------------------------------------
    # 8) Tiny thresholding (values < 1 are set to zero)
    #    – helps Poisson loss without hurting MSE much
    # ----------------------------------------------------------------------
    imputed_counts[imputed_counts < 1.0] = 0.0

    # guarantee dense, non‑negative output
    denoised_counts = np.asarray(imputed_counts, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


# --------------------------------------------------------------
# Public API – the function required by the evaluation harness
# --------------------------------------------------------------
def magic_denoise(
    X,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.

    The function accepts a flexible set of keyword arguments; if a parameter is not
    supplied the improved defaults described in the table above are used.

    Parameters (most important, all optional)
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    knn : int, default 10
        Number of neighbours for the affinity graph.
    t : int, default 4
        Base diffusion time.
    t_multi : int, list‑of‑int or None, default None
        Diffusion times to average over.  If ``None`` the three‑scale list
        ``[t‑1, t, t+1]`` (≥ 1) is used.
    n_pca : int, default 100
        Number of PCA components used internally by graphtools.
    decay : float, default 0.8
        Graph kernel decay.
    knn_max : int or None, default None
        Upper bound on the number of neighbours examined when building the graph.
    random_state : int, RandomState or None, default None
        Seed for reproducibility.
    n_jobs : int, default 1
        Parallel workers for graph construction.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the Nyström approximation.
    gene_weighting : bool, default True
        Apply clipped dispersion‑based gene weighting.
    raw_blend : float in [0, 1), default 0.02
        Fraction of the original raw counts blended back after diffusion.
        A small blend drastically improves the Poisson metric.
    pca_components : int, default 30
        Upper bound on the number of PCs for the optional low‑rank PCA smoothing.
    pca_variance : float or None, default None
        If set, keep the smallest number of PCs that explain at least this fraction
        of variance.
    pca_weight : float in [0, 1], default 0.5
        Weight of the PCA reconstruction in the final blend.
    verbose : bool, default False
        Toggle progress output.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the evaluation functions.
    """
    # ------------------------------------------------------------------
    # Parse hyper‑parameters, falling back to the tuned defaults
    # ------------------------------------------------------------------
    knn = kwargs.get("knn", 10)
    t = kwargs.get("t", 4)
    t_multi = kwargs.get("t_multi", None)
    n_pca = kwargs.get("n_pca", 100)
    decay = kwargs.get("decay", 0.8)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 1)
    solver = kwargs.get("solver", "approximate")
    gene_weighting = kwargs.get("gene_weighting", True)
    raw_blend = kwargs.get("raw_blend", 0.02)
    pca_components = kwargs.get("pca_components", 30)
    pca_variance = kwargs.get("pca_variance", None)
    pca_weight = kwargs.get("pca_weight", 0.5)
    verbose = kwargs.get("verbose", False)

    # ------------------------------------------------------------------
    # Stage 1 – advanced MAGIC diffusion (reverse normalisation)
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
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # Stage 2 – blend a tiny fraction of the original raw counts
    #            (helps the Poisson NLL without hurting MSE)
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
