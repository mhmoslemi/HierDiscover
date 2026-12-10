# ------------------------------------------------------------
#  Imports
# ------------------------------------------------------------
import numpy as np
import graphtools
import scprep
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state

# ------------------------------------------------------------
#  Helper functions – all top‑level (no closures / lambdas)
# ------------------------------------------------------------

def _sqrt_libsize_normalise(X):
    """
    Apply variance‑stabilising square‑root transform and
    library‑size normalisation (rows sum to 1).  The original library
    sizes are returned so that we can back‑transform later.
    """
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)
    # `rescale=1` forces each cell to sum to exactly 1.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )
    return X_norm, libsize


def _build_graph(
    X_norm,
    knn,
    n_pca,
    knn_max,
    decay,
    random_state,
    n_jobs,
    solver,
):
    """
    Construct a `graphtools.Graph`.  The graph internally performs a
    PCA on the (already PCA‑reduced) data if the dimensionality is
    larger than ``n_pca``.
    """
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
    # Choose the data representation that the diffusion will work on
    if solver == "approximate":
        data = graph.data_nu          # Nyström‑approximated (fast)
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)  # exact
    diff_op = graph.diff_op           # row‑stochastic diffusion operator
    return graph, data, diff_op


def _diffuse(data, diff_op, n_steps):
    """
    Perform diffusion by repeated left‑multiplication with the
    diffusion operator.
    """
    out = data
    for _ in range(n_steps):
        out = diff_op.dot(out)
    return out


def _back_transform(data_imputed, libsize, graph, solver):
    """
    Undo the square‑root transform and restore the original library size.
    """
    # Return from the Nyström space if we used the approximate solver
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Undo sqrt → square
    data_imputed = np.square(data_imputed)

    # Multiply by original library size (row‑wise)
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )
    return data_imputed


def _pca_smoothing(
    counts,
    pca_components=30,
    pca_variance=None,
    weight=0.4,
    random_state=None,
):
    """
    Low‑rank reconstruction of ``log1p``‑transformed counts.
    ``weight`` controls how much of the reconstruction is blended in.
    """
    if weight <= 0.0:
        return counts
    rs = check_random_state(random_state)

    # Log‑transform – stabilises variance across the dynamic range
    log_counts = np.log1p(counts)

    # Center genes (zero‑mean columns) – required for PCA
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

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
        # keep just enough PCs to explain the desired variance
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = np.searchsorted(cumvar, pca_variance) + 1
        low_dim = low_dim[:, :n_keep]
        # Pad with zeros to keep the same shape for the inverse transform
        pad_width = ((0, 0), (0, max_pc - n_keep))
        low_dim = np.pad(low_dim, pad_width, constant_values=0)
    recon_centered = pca.inverse_transform(low_dim)

    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # Blend the original MAGIC output with the low‑rank reconstruction
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


def _sparsify(denoised, threshold=0.5):
    """
    Zero‑out extremely small values.  The default 0.5 is a safe
    compromise – values below half a count are almost certainly
    technical noise and contribute disproportionately to the Poisson
    NLL.
    """
    den = denoised.copy()
    den[den < threshold] = 0.0
    return den


# ------------------------------------------------------------
#  Core MAGIC diffusion routine (kept identical in spirit to the
#  reference implementation but with the adaptive defaults)
# ------------------------------------------------------------

def _run_magic_core(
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
    """
    Perform the reverse‑normalisation MAGIC diffusion.
    Returns a dense (n_cells, n_genes) array of denoised counts.
    """
    # 1) √‑transform + library‑size normalisation (rows sum to 1)
    X_norm, libsize = _sqrt_libsize_normalise(X)

    # 2) Build the affinity graph (internally does a small PCA)
    graph, data, diff_op = _build_graph(
        X_norm,
        knn=knn,
        n_pca=n_pca,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
    )

    # 3) Diffusion
    data_imputed = _diffuse(data, diff_op, t)

    # 4) Back‑transform to the original count space
    denoised = _back_transform(data_imputed, libsize, graph, solver)

    # 5) Final safety – dense, non‑negative
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised


# ------------------------------------------------------------
#  Public API – the improved denoising function
# ------------------------------------------------------------

def magic_denoise(
    X,
    knn=None,
    t=3,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    solver="approximate",
    # PCA‑post‑processing
    pca_components=30,
    pca_variance=None,
    pca_weight=0.4,
    # Sparsification
    threshold=0.5,
    # Misc
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    knn : int or None, optional
        Number of neighbours for the graph.  If ``None`` (default) an
        adaptive value based on the number of cells is used:
        ``min(max(int(sqrt(n_cells) / 2), 5), 30)``.
    t : int, default 3
        Diffusion time (number of matrix multiplications).
    n_pca : int, default 50
        Number of PCs used internally by :class:`graphtools.Graph`.
    decay : float, default 1.0
        Graph decay parameter.
    knn_max : int or None, optional
        Upper bound on neighbour candidates (defaults to ``knn * 3``).
    random_state : int or ``np.random.RandomState``, optional
        For reproducible graph construction.
    n_jobs : int, default 1
        Parallel workers for the graph construction.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the Nyström approximation (fast) or the exact
        diffusion operator.

    pca_components : int, default 30
        Maximum number of PCs for the optional low‑rank PCA smoothing.
    pca_variance : float in (0, 1] or None
        If given, keep enough components to explain this fraction of variance.
    pca_weight : float in [0, 1], default 0.4
        How much of the PCA reconstruction is blended in (0 → no PCA step).

    threshold : float, default 0.5
        Values smaller than this are set to exactly zero after the full
        denoising pipeline (helps Poisson loss).

    verbose : bool, default False
        If True, prints a few progress messages.
    **kwargs
        Additional keyword arguments are ignored – kept for compatibility
        with earlier versions of the function.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the supplied evaluation functions.
    """
    # ------------------------------------------------------------------
    #  Parameter handling / lightweight auto‑tuning
    # ------------------------------------------------------------------
    n_cells = X.shape[0]

    if knn is None:
        # Adaptive neighbour size: sqrt(N) / 2, clipped to a sensible range
        knn = int(np.sqrt(n_cells) / 2)
        knn = max(knn, 5)
        knn = min(knn, 30)

    if knn_max is None:
        knn_max = knn * 3

    # Guard against absurdly large PCA dimensions (graph already does its own PCA)
    if n_pca is None or n_pca > X.shape[1]:
        n_pca = min(100, X.shape[1])

    if verbose:
        print(f"[magic_denoise] knn={knn}, t={t}, n_pca={n_pca}, n_jobs={n_jobs}")

    # ------------------------------------------------------------------
    #  Stage 1 – classic MAGIC diffusion (reverse normalisation)
    # ------------------------------------------------------------------
    denoised = _run_magic_core(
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

    # ------------------------------------------------------------------
    #  Stage 2 – optional low‑rank PCA smoothing (helps MSE)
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
    #  Stage 3 – sparsify very small entries (improve Poisson loss)
    # ------------------------------------------------------------------
    if threshold is not None and threshold > 0:
        denoised = _sparsify(denoised, threshold=threshold)

    # ------------------------------------------------------------------
    #  Final safety – ensure dense, non‑negative float64 array
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
