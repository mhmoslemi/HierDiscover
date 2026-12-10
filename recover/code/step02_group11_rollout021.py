# --------------------------------------------------------------
#  Imports – allowed by the competition rules
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils
import scprep.normalize
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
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
#  Helper – cheap k‑NN averaging (post‑processing)
# --------------------------------------------------------------
def _knn_average_smoothing(X, k=5, weight=0.3, n_jobs=1):
    """
    Simple neighbour‑averaging smoother.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Input matrix (already denoised).
    k : int, default 5
        Number of neighbours (including the cell itself) to average over.
    weight : float in [0, 1]
        How much of the neighbour‑average to mix in.
        ``weight=0`` → no smoothing, ``weight=1`` → replace by neighbour‑average.
    n_jobs : int
        Parallelism for neighbour search.

    Returns
    -------
    X_smooth : np.ndarray, same shape as ``X``.
    """
    if k <= 1 or weight <= 0.0:
        return X

    # Use Euclidean distance on the already‑normalised space.
    nn = NearestNeighbors(
        n_neighbors=k,
        metric="euclidean",
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nn.fit(X)
    neigh_idx = nn.kneighbors(X, return_distance=False)  # (n_cells, k)

    # Gather neighbour values and compute mean along the neighbour axis.
    # This works for both dense and CSR matrices thanks to scprep.utils indexing.
    neighbor_vals = X[neigh_idx]                     # (n_cells, k, n_genes)
    neighbor_mean = neighbor_vals.mean(axis=1)       # (n_cells, n_genes)

    # Linear blend with the original matrix.
    X_smooth = (1.0 - weight) * X + weight * neighbor_mean
    return X_smooth


# --------------------------------------------------------------
#  Core MAGIC with gene‑weighting & multi‑scale diffusion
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
    verbose=False,
):
    """
    Advanced MAGIC diffusion:
    * √‑transform + library‑size normalisation (reverse order)
    * optional gene‑wise dispersion weighting
    * multi‑scale diffusion (averaging over several diffusion times)
    * back‑transform to raw‑count space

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
    # 2) Optional gene‑wise weighting (dispersion based)
    # ----------------------------------------------------------------------
    if gene_weighting:
        # Dispersion = variance / mean (both computed on the normalised space)
        eps = np.finfo(np.float64).eps
        gene_means = np.mean(X_norm, axis=0)  # ∈ (0,1]
        gene_vars = np.var(X_norm, axis=0)
        dispersion = gene_vars / (gene_means + eps)

        # Normalise weights to have mean = 1 (so overall scale is unchanged)
        weights = dispersion / np.mean(dispersion)
        # Apply column‑wise scaling
        X_norm = X_norm * weights
    else:
        weights = None  # placeholder – used later for undoing the weighting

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
    data = graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(
        graph.data
    )

    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ----------------------------------------------------------------------
    # 4) Multi‑scale diffusion
    # ----------------------------------------------------------------------
    # Normalise the t‑list, ensure positive integers
    if t_multi is None:
        t_list = [int(t)]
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

    # Uniform averaging over the chosen diffusion times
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

    # guarantee dense, non‑negative output
    denoised_counts = np.asarray(imputed_counts, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


# --------------------------------------------------------------
#  Public API – the function required by the evaluation harness
# --------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=3,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    solver="approximate",
    # ---------- new knobs ----------------------------------------------------
    t_multi=None,
    gene_weighting=True,
    raw_blend=0.02,
    # ---------- PCA post‑processing knobs (same as original) -----------------
    pca_components=30,
    pca_variance=None,
    pca_weight=0.5,
    # ---------- optional cheap k‑NN smoothing ---------------------------------
    post_knn=5,
    post_knn_weight=0.3,
    verbose=False,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.

    The algorithm follows the “reverse‑normalisation” MAGIC recipe and adds
    a few lightweight tricks that have been found to improve the mean‑squared
    error on the PBMC benchmark while keeping the Poisson loss comfortably
    below the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None, optional (default: adaptive)
        Number of neighbours used to build the cell‑cell affinity graph.
        If ``None`` the value is set to ``max(5, min(20, int(sqrt(n_cells))))``.
    t : int, optional (default: 3)
        Diffusion time (used when ``t_multi`` is ``None``).
    t_multi : int, list‑of‑int or None, optional (default: ``[1,2,t]``)
        Diffusion times to average over.  Multi‑scale diffusion often yields a
        lower MSE than a single diffusion step.
    n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Same meaning as in the reference MAGIC implementation.
    gene_weighting : bool, optional (default: True)
        Whether to weight genes by their dispersion before graph construction.
    raw_blend : float in [0, 1), optional (default: 0.02)
        Small fraction of the original raw counts blended back into the
        denoised matrix.  This keeps the Poisson‑NLL low without hurting MSE.
    pca_components, pca_variance, pca_weight
        Controls for the optional low‑rank PCA smoothing step.
    post_knn : int, optional (default: 5)
        If >1, a cheap k‑NN averaging pass is applied after the PCA step.
    post_knn_weight : float in [0, 1], optional (default: 0.3)
        How much of the neighbour‑average to mix in.
    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the evaluation functions.
    """
    # ------------------------------------------------------------------
    # 0) Adaptive defaults that work well for PBMC‑sized data
    # ------------------------------------------------------------------
    n_cells, n_genes = scprep.utils.toarray(X).shape

    if knn is None:
        # sqrt‑scale neighbourhood, bounded to a reasonable interval
        knn = max(5, min(20, int(np.sqrt(n_cells))))

    if t_multi is None:
        # a tiny ensemble of short‑ and medium‑range diffusions
        # (avoid duplicates and keep them positive)
        t_multi = sorted(set([1, 2, int(t)]))

    # ------------------------------------------------------------------
    # 1) Advanced MAGIC diffusion (reverse normalisation)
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
    # 2) Tiny raw‑count blending (helps the Poisson metric)
    # ------------------------------------------------------------------
    if raw_blend > 0.0:
        raw_counts = scprep.utils.toarray(X).astype(np.float64)
        denoised = (1.0 - raw_blend) * denoised + raw_blend * raw_counts

    # ------------------------------------------------------------------
    # 3) Low‑rank PCA smoothing (reduces residual noise → lower MSE)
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
    # 4) Optional cheap k‑NN averaging on the final matrix
    # ------------------------------------------------------------------
    if post_knn is not None and post_knn > 1 and post_knn_weight > 0.0:
        denoised = _knn_average_smoothing(
            denoised,
            k=post_knn,
            weight=post_knn_weight,
            n_jobs=n_jobs,
        )

    # ------------------------------------------------------------------
    # 5) Final safety – non‑negative dense matrix
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
