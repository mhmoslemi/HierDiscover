# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (single file, no I/O)
# --------------------------------------------------------------
import numpy as np
import graphtools
import scprep
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state


# ------------------------------------------------------------------
#  Helper – reverse (sqrt) normalisation  (see original implementation)
# ------------------------------------------------------------------
def _reverse_normalize(X):
    """√‑transform + library‑size normalisation (rescale=1)."""
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )
    return X_norm, libsize


# ------------------------------------------------------------------
#  Core diffusion – single run (exactly as the reference MAGIC)
# ------------------------------------------------------------------
def _run_magic_once(
    X,
    knn,
    t,
    n_pca,
    decay,
    knn_max,
    random_state,
    n_jobs,
    solver,
):
    X_norm, libsize = _reverse_normalize(X)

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
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # diffusion
    data_imputed = data
    for _ in range(t):
        data_imputed = graph.diff_op.dot(data_imputed)

    # back‑transform
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    data_imputed = np.square(data_imputed)
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )
    denoised = np.asarray(data_imputed, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised


# ------------------------------------------------------------------
#  Ensemble diffusion – reuse one graph, compute (t‑1, t, t+1)
# ------------------------------------------------------------------
def _run_magic_ensemble(
    X,
    knn,
    base_t,
    n_pca,
    decay,
    knn_max,
    random_state,
    n_jobs,
    solver,
    ensemble_weights,
):
    """
    Run MAGIC diffusion for three consecutive diffusion times and blend them.
    The graph is built only once, which keeps the runtime low.
    """
    X_norm, libsize = _reverse_normalize(X)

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
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # diffusion times to evaluate (always ≥1)
    t_vals = sorted(
        {t for t in (base_t - 1, base_t, base_t + 1) if t >= 1}
    )
    max_t = max(t_vals)

    # default symmetric weights (0.25/0.5/0.25) – fallback to uniform if only 2 t
    if ensemble_weights is None:
        if len(t_vals) == 3:
            weights = np.array([0.25, 0.5, 0.25])
        else:  # len == 2 (happens when base_t == 1)
            weights = np.array([0.5, 0.5])
    else:
        weights = np.asarray(ensemble_weights, dtype=np.float64)
        if len(weights) != len(t_vals):
            raise ValueError(
                "Length of ensemble_weights must match number of diffusion times"
            )
    weights = weights / weights.sum()

    # run diffusion once, store the intermediate results we need
    imputed_by_t = {}
    cur = data
    for step in range(1, max_t + 1):
        cur = graph.diff_op.dot(cur)
        if step in t_vals:
            imputed_by_t[step] = cur.copy()

    # blend the three back‑transformed matrices
    denoised = None
    for w, t_cur in zip(weights, t_vals):
        imputed = imputed_by_t[t_cur]

        if solver == "approximate":
            imputed = graph.inverse_transform(imputed, columns=None)

        imputed = np.square(imputed)
        imputed = scprep.utils.matrix_vector_elementwise_multiply(
            imputed, libsize, axis=0
        )

        if denoised is None:
            denoised = w * imputed
        else:
            denoised += w * imputed

    denoised[denoised < 0] = 0.0
    return denoised


# ------------------------------------------------------------------
#  PCA smoothing – only on the most variable genes
# ------------------------------------------------------------------
def _pca_smoothing_subset(
    counts,
    top_genes=3000,
    pca_components=30,
    pca_variance=None,
    weight=0.4,
    random_state=None,
):
    """
    Low‑rank PCA smoothing applied to a subset of highly variable genes.
    The rest of the transcriptome is left untouched.
    """
    if weight <= 0.0:
        return counts

    rs = check_random_state(random_state)

    # gene‑wise variance in log‑space
    log_counts = np.log1p(counts)
    gene_var = np.var(log_counts, axis=0)

    if top_genes is None or top_genes >= counts.shape[1]:
        idx = np.arange(counts.shape[1])
    else:
        # argpartition is O(n); we keep the *unsorted* top‑variance indices
        idx = np.argpartition(-gene_var, top_genes)[:top_genes]

    sub_counts = counts[:, idx]

    # centre the log‑transformed data (required for PCA)
    gene_means = np.mean(np.log1p(sub_counts), axis=0, keepdims=True)
    log_centered = np.log1p(sub_counts) - gene_means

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
        # pad with zeros to feed the original number of components to inverse_transform
        low_dim = np.pad(
            low_dim,
            ((0, 0), (0, max_pc - n_keep)),
            constant_values=0,
        )
        recon_centered = pca.inverse_transform(low_dim)
    else:
        recon_centered = pca.inverse_transform(low_dim)

    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # blend the original and the PCA reconstruction
    blended = (1.0 - weight) * sub_counts + weight * recon_counts

    # write back into the full matrix
    out = counts.copy()
    out[:, idx] = blended
    return out


# ------------------------------------------------------------------
#  Public entry point – signature matches the problem statement
# ------------------------------------------------------------------
def magic_denoise(X, **kwargs):
    """
    Improved MAGIC‑style denoising.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    Optional keyword arguments (all have sensible defaults):
        knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver,
        ensemble (bool), ensemble_weights (list/array),
        pca_components, pca_variance, pca_weight, pca_top_genes,
        verbose.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the provided evaluation functions.
    """
    # ---------------------- diffusion hyper‑parameters ----------------------
    knn = kwargs.get("knn", 10)
    t = kwargs.get("t", 2)
    n_pca = kwargs.get("n_pca", 100)
    decay = kwargs.get("decay", 0.5)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 2)
    solver = kwargs.get("solver", "approximate")

    # ---------------------- ensemble options ----------------------------
    ensemble = kwargs.get("ensemble", True)
    ensemble_weights = kwargs.get("ensemble_weights", None)

    # ---------------------- PCA‑smoothing options -----------------------
    pca_components = kwargs.get("pca_components", 30)
    pca_variance = kwargs.get("pca_variance", None)
    pca_weight = kwargs.get("pca_weight", 0.4)
    pca_top_genes = kwargs.get("pca_top_genes", 3000)

    verbose = kwargs.get("verbose", False)

    # sanity for knn_max
    if knn_max is None:
        knn_max = knn * 3

    # ---------------------- diffusion (with optional ensemble) ----------
    if ensemble:
        denoised = _run_magic_ensemble(
            X,
            knn=knn,
            base_t=t,
            n_pca=n_pca,
            decay=decay,
            knn_max=knn_max,
            random_state=random_state,
            n_jobs=n_jobs,
            solver=solver,
            ensemble_weights=ensemble_weights,
        )
    else:
        denoised = _run_magic_once(
            X,
            knn=knn,
            t=t,
            n_pca=n_pca,
            decay=decay,
            knn_max=knn_max,
            random_state=random_state,
            n_jobs=n_jobs,
            solver=solver,
        )

    # ---------------------- low‑rank PCA smoothing -----------------------
    if pca_weight > 0.0:
        denoised = _pca_smoothing_subset(
            denoised,
            top_genes=pca_top_genes,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=pca_weight,
            random_state=random_state,
        )

    # ---------------------- final safety -------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
