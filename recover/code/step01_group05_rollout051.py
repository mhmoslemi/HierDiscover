import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
# Helper: library‑size normalisation (fallback if scprep version missing)
# ----------------------------------------------------------------------
def _library_size_normalize(mat, rescale=1.0, return_library_size=False):
    """
    Row‑wise library‑size normalisation.
    Each row is divided by its sum and then multiplied by ``rescale``.
    If ``return_library_size`` is True the original row sums are also returned.
    """
    mat = np.asarray(mat, dtype=np.float64)
    row_sum = mat.sum(axis=1, keepdims=True)
    # avoid division by zero – rows that are all‑zero stay zero
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = np.where(row_sum != 0, mat / row_sum * rescale, 0.0)
    if return_library_size:
        # squeeze to 1‑D for later broadcasting
        return norm, row_sum.squeeze()
    else:
        return norm


# ----------------------------------------------------------------------
# Core MAGIC diffusion (square‑root transform) – now with averaged diffusion
# ----------------------------------------------------------------------
def _run_magic(
    X,
    knn,
    t,
    n_pca,
    decay,
    knn_max,
    random_state,
    n_jobs,
    solver,
    average_t=True,
    verbose=False,
):
    """
    Perform the original reverse‑normalisation MAGIC diffusion, but
    optionally average the intermediate diffusion steps (more robust).
    """
    # 1) √‑transform and library‑size normalisation (reverse order)
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)

    # use scprep if available, otherwise fall back to our tiny wrapper
    try:
        X_norm, libsize = scprep.normalize.library_size_normalize(
            X_sqrt, rescale=1, return_library_size=True
        )
    except Exception:  # pragma: no cover
        X_norm, libsize = _library_size_normalize(
            X_sqrt, rescale=1, return_library_size=True
        )

    # 2) Build the graph (graphtools does an internal PCA)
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
    diff_op = graph.diff_op

    # data on which diffusion is performed
    if solver == "approximate":
        data = graph.data_nu  # Nyström‑approximated data (dense)
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # 3) Diffusion (average of the first ``t`` steps)
    if t <= 0:
        data_imputed = data
    else:
        data_imputed = data
        if average_t:
            acc = np.zeros_like(data_imputed, dtype=np.float64)
            for _ in range(t):
                data_imputed = diff_op.dot(data_imputed)
                acc += data_imputed
            data_imputed = acc / float(t)
        else:
            for _ in range(t):
                data_imputed = diff_op.dot(data_imputed)

    # 4) Inverse Nyström transform (if needed)
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # 5) Back‑transform to original space
    data_imputed = np.square(data_imputed)                     # undo √‑transform
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )  # restore library size

    # safety – non‑negative dense array
    denoised_counts = np.asarray(data_imputed, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


# ----------------------------------------------------------------------
# Optional low‑rank PCA smoothing (identical to the original version)
# ----------------------------------------------------------------------
def _pca_smoothing(
    counts,
    pca_components=30,
    pca_variance=None,
    weight=0.3,
    random_state=None,
):
    """
    Low‑rank PCA smoothing on ``log1p`` transformed counts.
    ``weight`` controls how much of the PCA reconstruction is blended in.
    """
    if weight <= 0.0:
        return counts
    rs = check_random_state(random_state)

    # variance stabilisation
    log_counts = np.log1p(counts)

    # centre genes (required for PCA)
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
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = np.searchsorted(cumvar, pca_variance) + 1
        low_dim = low_dim[:, :n_keep]
        # pad with zeros so that inverse_transform works on the original #components
        pad_width = ((0, 0), (0, max_pc - n_keep))
        low_dim = np.pad(low_dim, pad_width, constant_values=0.0)
    recon_centered = pca.inverse_transform(low_dim)

    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # blend – MAGIC output stays the dominant part
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# ----------------------------------------------------------------------
# Public API -----------------------------------------------------------
# ----------------------------------------------------------------------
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
    # post‑processing
    pca_components=30,
    pca_variance=None,
    pca_weight=0.18,
    # extra knobs introduced in this version
    average_t=True,
    original_weight=0.0,
    verbose=False,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC pipeline.

    The function follows the proven reverse‑normalisation order
    (√‑transform → library‑size normalisation → diffusion → back‑transform)
    and adds a few tweaks that are lightweight yet improve the
    log‑normalised MSE while still satisfying the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver
        Same arguments as the original implementation.
    pca_components, pca_variance, pca_weight
        Parameters for the optional low‑rank PCA smoothing step.
    average_t : bool, default True
        If True, average the first ``t`` diffusion steps instead of using
        the ``t``‑th power of the diffusion operator.
    original_weight : float in [0, 1], default 0.0
        Weight of the raw input matrix when blending with the denoised
        output (helps guard against over‑smoothing of rare genes).
    verbose : bool, default False
        Print basic progress information when set.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, ``float64``).
    """
    # ------------------------------------------------------------------
    # 0) sensible defaults that depend on the data size
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X)
    n_cells, n_genes = X.shape

    if knn is None:
        # √n_cells is a common heuristic; clip to a reasonable interval
        knn = max(5, min(30, int(np.sqrt(n_cells))))
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print(f"[magic_denoise] n_cells={n_cells}, n_genes={n_genes}")
        print(f"[magic_denoise] knn={knn}, t={t}, average_t={average_t}")

    # ------------------------------------------------------------------
    # 1) MAGIC diffusion (core)
    # ------------------------------------------------------------------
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
        average_t=average_t,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # 2) Optional blend with the raw matrix (protect rare genes)
    # ------------------------------------------------------------------
    if original_weight > 0.0:
        # ensure raw matrix is float for blending
        raw_float = X.astype(np.float64)
        denoised = (1.0 - original_weight) * denoised + original_weight * raw_float

    # ------------------------------------------------------------------
    # 3) Optional low‑rank PCA smoothing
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
    # 4) Final safety: non‑negative dense array
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0

    return denoised
