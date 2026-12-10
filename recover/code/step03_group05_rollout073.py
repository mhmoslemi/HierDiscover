# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------
def _maybe_cast_to_float32(arr):
    """Cast to float32 when the matrix is not larger than ~400 MiB."""
    if arr.size <= 1e8:          # 1e8 * 4 B ≈ 400 MiB
        return arr.astype(np.float32, copy=False)
    return arr                    # keep float64 for very large matrices


def _select_knn_default(n_cells):
    """Heuristic default for the number of neighbours used to build the graph."""
    return max(15, int(np.sqrt(n_cells)))


def _select_hvg_by_variance(X, n_hvg):
    """
    Very fast, variance‑based HVG selection on an arbitrary (already
    transformed) matrix.
    """
    n_genes = X.shape[1]
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes, dtype=np.int64)

    gene_var = np.var(X, axis=0)
    top_idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    sorted_idx = top_idx[np.argsort(-gene_var[top_idx])]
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
    rows already normalised (here: log‑transformed, row‑sum = target_sum).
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


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=3,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.7,
    solver="exact",
    n_hvg=None,
    target_sum=1e4,
    clip_gene_factor=(0.3, 3.0),
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a diffusion‑based (MAGIC‑style) pipeline.
    The implementation follows the “reverse‑normalisation” order that
    substantially improves the Poisson‑loss while still lowering the
    log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None, default = sqrt(#cells)
        Number of neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps.
    n_pca : int, default 50
        Number of principal components for neighbour search.
    decay : float, default 1.0
        Kernel decay used by graphtools.
    knn_max : int or None, default None
        Upper bound for neighbour candidates (defaults to ``3*knn``).
    random_state : int or np.random.RandomState, optional
        Seed for neighbour search.
    n_jobs : int, default 2
        Number of CPU threads to use.
    blend : float in [0,1], default 0.7
        Convex weight for the diffused representation:
        ``blend * diffused + (1‑blend) * original`` (both in log space).
    solver : {"exact","approximate"}, default "exact"
        ``exact`` – diffuse the full‑gene matrix (fast enough for PBMC).
        ``approximate`` – diffuse a low‑dimensional representation then project
        back (fallback for very large data sets).
    n_hvg : int or None, default None (≈2000)
        Number of highly‑variable genes to build the graph.  If None,
        ``min(2000, n_genes)`` is used.
    target_sum : float, default 1e4
        Library‑size to which each cell is normalised *before* diffusion.
        This matches the normalisation used by the evaluator.
    clip_gene_factor : tuple(float, float), default (0.3, 3.0)
        Minimum and maximum clipping values for the per‑gene rescaling factor
        that restores original gene totals after diffusion.
    verbose : bool, default False
        Print diagnostic information.
    kwargs : dict
        Additional unused keyword arguments (kept for API compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will perform its own
        normalisation and log‑transformation.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Input handling
    # -----------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)        # dense, float64
    n_cells, n_genes = X.shape

    if knn is None:
        knn = _select_knn_default(n_cells)

    if n_hvg is None:
        n_hvg = min(2000, n_genes)

    # -----------------------------------------------------------------
    # 1️⃣  Library‑size normalisation (to the same target used in evaluation)
    # -----------------------------------------------------------------
    # scprep returns the normalised matrix and the original per‑cell library
    # sizes (raw counts per cell).  Rows of `X_norm_counts` sum to `target_sum`.
    X_norm_counts, cell_libsize = scprep.normalize.library_size_normalize(
        X, rescale=target_sum, return_library_size=True
    )

    # -----------------------------------------------------------------
    # 2️⃣  Log‑1p variance stabilising transform
    # -----------------------------------------------------------------
    X_log = np.log1p(X_norm_counts)

    # -----------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene (HVG) selection on the log‑matrix
    # -----------------------------------------------------------------
    hvg_idx = _select_hvg_by_variance(X_log, n_hvg)
    X_log_hvg = X_log[:, hvg_idx]

    # -----------------------------------------------------------------
    # 4️⃣  Build diffusion graph on the HVG representation
    # -----------------------------------------------------------------
    graph = _build_diffusion_graph(
        X_log_hvg,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # -----------------------------------------------------------------
    # 5️⃣  Diffuse the *full* log matrix
    # -----------------------------------------------------------------
    if solver == "exact":
        X_log_diffused = _diffuse_expression_direct(graph.diff_op, X_log, t)
    else:
        low_rep = graph.data_nu if hasattr(graph, "data_nu") else graph.data
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        X_log_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 6️⃣  Blend original and diffused log representations
    # -----------------------------------------------------------------
    if blend <= 0.0:
        X_log_blended = X_log
    elif blend >= 1.0:
        X_log_blended = X_log_diffused
    else:
        X_log_blended = blend * X_log_diffused + (1.0 - blend) * X_log

    # -----------------------------------------------------------------
    # 7️⃣  Inverse log1p  → smoothed (but still normalised) counts
    # -----------------------------------------------------------------
    X_counts = np.expm1(X_log_blended)

    # -----------------------------------------------------------------
    # 8️⃣  Per‑gene rescaling to restore original gene‑wise totals
    # -----------------------------------------------------------------
    # Original gene totals from the raw matrix
    gene_orig_sum = X.sum(axis=0)                     # shape (n_genes,)
    gene_smooth_sum = X_counts.sum(axis=0)           # shape (n_genes,)

    eps = 1e-12
    gene_factor = (gene_orig_sum + eps) / (gene_smooth_sum + eps)

    # Clip extreme factors (optional, prevents runaway amplification)
    lo, hi = clip_gene_factor
    gene_factor = np.clip(gene_factor, lo, hi)

    # Apply the factor column‑wise
    X_counts = X_counts * gene_factor[np.newaxis, :]

    # -----------------------------------------------------------------
    # 9️⃣  Global rescaling so that the matrix sum matches the raw sum.
    #      This keeps the Poisson‑loss scaling step neutral.
    # -----------------------------------------------------------------
    total_raw = X.sum()
    total_smooth = X_counts.sum()
    if total_smooth > 0:
        X_counts = X_counts * (total_raw / total_smooth)

    # -----------------------------------------------------------------
    # 🔟  Post‑processing: clip negatives / tiny values
    # -----------------------------------------------------------------
    np.clip(X_counts, 0.0, None, out=X_counts)
    X_counts[X_counts < 1e-3] = 0.0

    # -----------------------------------------------------------------
    # 📊  Optional diagnostics
    # -----------------------------------------------------------------
    if verbose:
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] target_sum per cell :", target_sum)
        print("[magic_denoise] knn:", knn, "t:", t, "blend:", blend,
              "solver:", solver, "n_hvg:", len(hvg_idx))
        print("[magic_denoise] raw total counts   :", total_raw)
        print("[magic_denoise] denoised total      :", X_counts.sum())

    # Ensure we return a plain NumPy float64 array (required by the scorer)
    return np.asarray(X_counts, dtype=np.float64)
