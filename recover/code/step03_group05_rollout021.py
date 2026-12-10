# -------------------------------------------------------------
# Imports (allowed libraries only)
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=True):
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe) to raw counts
    and then row‑normalise to a unit sum.

    Returns
    -------
    X_norm : np.ndarray (float64) – rows sum to 1
    libsize : np.ndarray – Σ VST per cell (used for the inverse step)
    X_trans : np.ndarray – the VST‑transformed matrix (still in count space)
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # Anscombe: 2 * sqrt(x + 3/8)
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)

    # Row‑normalise to sum‑to‑one while returning the original library size
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize, X_trans


def _inverse_variance_transform(X_normed, libsize, use_anscombe=True):
    """
    Invert the VST applied by `_variance_stabilise_counts` and restore the
    (Anscombe / sqrt) based library size.
    """
    if use_anscombe:
        # (x/2)^2 - 3/8  (clip negatives to zero)
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    # Rescale each cell by its original VST library size
    denoised = X_inv * libsize[:, np.newaxis]
    return denoised


def _select_knn_default(n_cells, factor=1.5):
    """
    Heuristic for the number of neighbours.
    Uses `sqrt(n_cells) * factor` with a lower bound of 15.
    """
    knn = int(np.sqrt(n_cells) * factor)
    return max(15, knn)


def _select_hvg_by_variance(X, n_hvg):
    """
    Fast variance‑based selection of highly‑variable genes.
    Parameters
    ----------
    X : np.ndarray (float64), shape (n_cells, n_genes)
        Any transformed expression matrix (e.g. VST‑transformed counts).
    n_hvg : int or None
        Number of genes to keep.  If None or larger than the number of genes,
        all genes are returned.

    Returns
    -------
    idx : np.ndarray of int, length = min(n_hvg, n_genes)
    """
    n_genes = X.shape[1]
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes, dtype=np.int64)

    # Per‑gene variance (float64)
    gene_var = np.var(X, axis=0)
    # Unsorted top‑n indices
    top_idx_unsorted = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    # Sort decreasing for reproducibility
    sorted_idx = top_idx_unsorted[np.argsort(-gene_var[top_idx_unsorted])]
    return sorted_idx


def _build_diffusion_graph(
    X_norm,
    knn=30,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
):
    """
    Construct a `graphtools.Graph` from a (cells × features) matrix that has
    rows already normalised to sum to 1.
    """
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _diffuse_expression_direct(diff_op, X, t):
    """
    Repeated multiplication implements `t` diffusion steps.
    """
    if t <= 0:
        return X
    out = X
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _maybe_cast_to_float32(arr):
    """
    Cast to float32 when the matrix is not larger than ~400 MiB.
    This saves memory (and a bit of time) during the dense diffusion
    multiplication.
    """
    # 1e8 entries × 4 bytes ≈ 400 MiB → safe threshold a little below that
    if arr.size <= 1e8:
        return arr.astype(np.float32, copy=False)
    return arr  # keep float64 for very large matrices


def _scale_to_original_libsize(denoised, raw_counts, eps=1e-12):
    """
    Rescale every cell of the denoised matrix so that its total matches the
    original raw library size.  This does not change the per‑cell *relative*
    gene expression but aligns the global scale used by the Poisson evaluator.

    Parameters
    ----------
    denoised : np.ndarray (float64), shape (n_cells, n_genes)
        Matrix after the inverse VST (still raw‑count‑like).
    raw_counts : np.ndarray (int or float), same shape as input X
        The original integer count matrix.

    Returns
    -------
    scaled : np.ndarray (float64) – same shape as ``denoised``.
    """
    cell_sum_raw = raw_counts.sum(axis=1)
    cell_sum_den = denoised.sum(axis=1)
    # Avoid division by zero – if a row became all‑zero keep it zero
    scale = np.divide(cell_sum_raw,
                      cell_sum_den + eps,
                      out=np.ones_like(cell_sum_raw),
                      where=cell_sum_den > eps)
    # Broadcast scaling factor across genes
    scaled = denoised * scale[:, np.newaxis]
    return scaled


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    knn_factor=1.5,
    t=4,
    n_pca=50,
    decay=0.8,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.8,
    use_anscombe=True,
    solver="exact",
    n_hvg=None,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using an improved MAGIC‑style pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None (default: sqrt(#cells) × ``knn_factor``)
        Number of neighbours for the affinity graph.
    knn_factor : float, default 1.5
        Multiplicative factor applied to the sqrt‑based neighbour heuristic.
    t : int, default 4
        Number of diffusion steps (integer).
    n_pca : int, default 50
        Number of principal components for neighbour search.
    decay : float, default 0.8
        Kernel decay used by ``graphtools.Graph``.
    knn_max : int or None, default None
        Upper bound for neighbour candidates (defaults to ``3*knn``).
    random_state : int or np.random.RandomState, optional
        Seed for neighbour search.
    n_jobs : int, default 2
        Number of CPU threads used for graph construction.
    blend : float in [0,1], default 0.8
        Convex weight for the diffused representation:
        ``blend * diffused + (1‑blend) * original``.
    use_anscombe : bool, default True
        Apply the Anscombe VST (2 √(x + 3/8)) instead of a simple √x.
    solver : {"exact","approximate"}, default "exact"
        ``exact`` – diffuse the full gene matrix (fast enough for PBMC).
        ``approximate`` – diffuse a low‑dimensional representation then
        project back (fallback for massive data).
    n_hvg : int or None, default None (≈min(3000, n_genes))
        Number of highly‑variable genes used to build the graph.
    verbose : bool, default False
        Print diagnostic information.
    kwargs : dict
        Additional unused keyword arguments (kept for API compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will perform its own
        normalisation and scaling.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Basic housekeeping
    # -----------------------------------------------------------------
    X = scprep.utils.toarray(X)          # ensure dense ndarray
    raw_counts = X.copy()                # keep a copy for the final scaling step
    n_cells, n_genes = X.shape

    # -----------------------------------------------------------------
    # 1️⃣  Choose neighbourhood size
    # -----------------------------------------------------------------
    if knn is None:
        knn = _select_knn_default(n_cells, factor=knn_factor)

    # -----------------------------------------------------------------
    # 2️⃣  Select HVGs (default ≈2000‑3000)
    # -----------------------------------------------------------------
    if n_hvg is None:
        n_hvg = min(3000, n_genes)
    # -----------------------------------------------------------------
    # 3️⃣  Variance‑stabilising transform (Anscombe by default)
    # -----------------------------------------------------------------
    X_norm, libsize, X_trans = _variance_stabilise_counts(
        X, use_anscombe=use_anscombe
    )  # X_norm rows sum to 1

    # Optionally cast to float32 to speed up the dense diffusion step
    X_norm = _maybe_cast_to_float32(X_norm)

    # -----------------------------------------------------------------
    # 4️⃣  Identify HVGs on the VST‑transformed data
    # -----------------------------------------------------------------
    hvg_idx = _select_hvg_by_variance(X_trans, n_hvg)

    # Sub‑set the normalised data to those HVGs for graph construction
    X_norm_hvg = X_norm[:, hvg_idx]

    # -----------------------------------------------------------------
    # 5️⃣  Build the diffusion graph on the HVG representation
    # -----------------------------------------------------------------
    graph = _build_diffusion_graph(
        X_norm_hvg,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # -----------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised expression matrix
    # -----------------------------------------------------------------
    if solver == "exact":
        # Direct diffusion on the dense (cells × genes) matrix
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:
        # Low‑dimensional diffusion then back‑projection (fallback for huge data)
        low_rep = graph.data_nu if hasattr(graph, "data_nu") else graph.data
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 7️⃣  Blend original and diffused representations
    # -----------------------------------------------------------------
    if blend <= 0.0:
        X_blended = X_norm
    elif blend >= 1.0:
        X_blended = X_diffused
    else:
        X_blended = blend * X_diffused + (1.0 - blend) * X_norm

    # -----------------------------------------------------------------
    # 8️⃣  Invert the VST and restore the (Anscombe‑based) library size
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False),
        libsize,
        use_anscombe=use_anscombe,
    )

    # -----------------------------------------------------------------
    # 9️⃣  Rescale each cell to its original raw library size
    # -----------------------------------------------------------------
    denoised = _scale_to_original_libsize(denoised, raw_counts)

    # -----------------------------------------------------------------
    # 🔟  Post‑processing – clip negatives / tiny values
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    # Anything below 1e‑3 contributes negligibly after the downstream log1p
    # and also inflates Poisson NLL, so force it to exact zero.
    denoised[denoised < 1e-3] = 0.0

    # -----------------------------------------------------------------
    # 📊  Optional diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_raw = float(raw_counts.sum())
        total_denoised = float(denoised.sum())
        per_cell_mean = denoised.mean(axis=1).mean()
        per_cell_std = denoised.mean(axis=1).std()
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts   :", total_raw)
        print("[magic_denoise] total denoised    :", total_denoised)
        print("[magic_denoise] per‑cell mean / std:", per_cell_mean, per_cell_std)
        print("[magic_denoise] knn:", knn, "t:", t, "blend:", blend,
              "solver:", solver, "n_hvg:", len(hvg_idx),
              "decay:", decay, "use_anscombe:", use_anscombe)

    # -----------------------------------------------------------------
    # 📦  Return a plain float64 ndarray (required by the evaluator)
    # -----------------------------------------------------------------
    return np.asarray(denoised, dtype=np.float64)
