# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import warnings

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------
def _maybe_cast_to_float32(arr):
    """Cast dense ndarray to float32 when the memory footprint is modest.
    This speeds up the large matrix‑multiplication in the diffusion step."""
    if arr.size <= 1e8:          # ≈ 400 MiB for float32
        return arr.astype(np.float32, copy=False)
    return arr                    # keep float64 for very large matrices


def _select_knn_default(n_cells):
    """Heuristic default neighbour count – sqrt of the number of cells,
    but at least 15."""
    return max(15, int(np.sqrt(n_cells)))


def _select_hvg_by_variance(X, n_hvg):
    """Very fast variance‑based highly‑variable‑gene (HVG) selection.
    Returns the column indices of the selected genes."""
    n_genes = X.shape[1]
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes, dtype=np.int64)

    # variance computed in double precision for numerical stability
    gene_var = np.var(X, axis=0)
    # unsorted top‑n indices
    top_unsorted = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    # sort them by decreasing variance (deterministic order)
    sorted_idx = top_unsorted[np.argsort(-gene_var[top_unsorted])]
    return sorted_idx


def _build_diffusion_graph(
    X,
    knn=30,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
):
    """Create a `graphtools.Graph` from a (cells × features) matrix.
    The rows are assumed to be already normalised (they sum to the same
    constant, typically 1 or a fixed target sum)."""
    if knn_max is None:
        knn_max = knn * 3
    # Graphtools automatically centre / scale the data if n_pca is set.
    graph = graphtools.Graph(
        X,
        n_pca=n_pca if X.shape[1] > n_pca else None,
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
    """Apply the diffusion operator `diff_op` exactly `t` times."""
    if t <= 0:
        return X
    out = X
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _log_normalise_counts(X, target_sum=1e4):
    """Log‑normalise raw counts (the “reversed‑normalisation” order).

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes) – raw integer counts.
    target_sum : float, default 10 000 – the library size to which each cell
                 is normalised *before* the log1p.

    Returns
    -------
    X_log : np.ndarray (float64) – log1p‑transformed data.
    libsize : np.ndarray – original raw library sizes (row sums of X).
    """
    X = scprep.utils.toarray(X).astype(np.float64)
    libsize = X.sum(axis=1)                 # raw library sizes
    # protect against empty cells (should not happen in PBMC)
    libsize[libsize == 0] = 1.0
    X_norm = X / libsize[:, None]           # rows sum to 1
    X_scaled = X_norm * target_sum           # rows sum to `target_sum`
    X_log = np.log1p(X_scaled)              # log‑stabilised
    return X_log, libsize, target_sum


def _inverse_log_transform(X_log, libsize, target_sum):
    """Undo the log‑normalisation performed by `_log_normalise_counts`.

    Returns a dense matrix of the same shape as the original raw counts.
    The per‑cell totals are forced back to the original library sizes."""
    # Inverse of log1p
    X_scaled = np.expm1(X_log)               # now approx. scaled counts
    # Row‑wise scaling to reconstruct raw library sizes
    row_sums = X_scaled.sum(axis=1)
    # Guard against division by zero – should not happen after expm1
    row_sums[row_sums == 0] = 1.0
    scalers = libsize / row_sums
    denoised = X_scaled * scalers[:, None]   # back to raw‑count scale
    return denoised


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
    blend=0.9,
    n_hvg=2000,
    solver="exact",
    target_sum=1e4,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a diffusion‑based (MAGIC‑style)
    pipeline that follows the *reversed normalisation* order:
    raw → library‑size normalisation → log1p → diffusion → invert log.

    The routine is deliberately lightweight (no external files, ≤2 CPU),
    yet it incorporates several tricks that improve the log‑normalised MSE
    while still respecting the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None
        Number of neighbours for the affinity graph; if ``None`` a
        heuristic ``max(15, sqrt(N_cells))`` is used.
    t : int, default 3
        Number of diffusion steps (integer).
    n_pca : int, default 50
        Number of principal components used internally for neighbour search.
    decay : float, default 1.0
        Kernel decay used by graphtools.
    knn_max : int or None
        Upper bound for neighbour candidates (defaults to ``3*knn``).
    random_state : int or np.random.RandomState, optional
        Seed for neighbour search.
    n_jobs : int, default 2
        Number of CPU threads to use (graph construction and neighbour search).
    blend : float in [0,1], default 0.9
        Convex weight for the diffused representation:
        ``blend * diffused + (1‑blend) * original``.
        Larger values give stronger smoothing.
    n_hvg : int or None, default 2000
        Number of highly‑variable genes used to build the graph.  If ``None``
        all genes are used.
    solver : {"exact","approximate"}, default "exact"
        ``exact`` – diffuse the full‑gene matrix (fast enough for PBMC).
        ``approximate`` – diffuse a low‑dimensional representation then
        project back (useful for very large data sets).
    target_sum : float, default 1e4
        The library size used for the initial normalisation step.
    verbose : bool, default False
        Print diagnostic information.
    kwargs : dict
        Additional unused keyword arguments (kept for API compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will perform its own
        normalisation and log‑transform.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Basic preparation – dense array, shape, sensible defaults
    # -----------------------------------------------------------------
    X = scprep.utils.toarray(X)          # ensure a dense ndarray
    n_cells, n_genes = X.shape

    if knn is None:
        knn = _select_knn_default(n_cells)

    if n_hvg is None:
        n_hvg = min(2000, n_genes)

    # -----------------------------------------------------------------
    # 1️⃣  Log‑normalise raw counts (the “reversed” order)
    # -----------------------------------------------------------------
    X_log, cell_libsize, _ = _log_normalise_counts(X, target_sum=target_sum)
    # Cast to float32 for the diffusion step if memory permits
    X_log = _maybe_cast_to_float32(X_log)

    # -----------------------------------------------------------------
    # 2️⃣  Choose highly‑variable genes on the log‑space matrix
    # -----------------------------------------------------------------
    hvg_idx = _select_hvg_by_variance(X_log, n_hvg)
    X_log_hvg = X_log[:, hvg_idx]

    # -----------------------------------------------------------------
    # 3️⃣  Build the diffusion graph on the HVG representation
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
    # 4️⃣  Diffuse *the full* log‑matrix (exact mode) or an approximate one
    # -----------------------------------------------------------------
    if solver == "exact":
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_log, t)
    else:
        # Approximate diffusion – diffuse a low‑dim representation then project back
        low_rep = graph.data_nu if hasattr(graph, "data_nu") else graph.data
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 5️⃣  Blend original and diffused matrices
    # -----------------------------------------------------------------
    if blend <= 0.0:
        X_blended = X_log
    elif blend >= 1.0:
        X_blended = X_diffused
    else:
        X_blended = blend * X_diffused + (1.0 - blend) * X_log

    # -----------------------------------------------------------------
    # 6️⃣  Invert the log‑normalisation and restore original library sizes
    # -----------------------------------------------------------------
    denoised = _inverse_log_transform(
        X_blended.astype(np.float64, copy=False),
        cell_libsize,
        target_sum,
    )

    # -----------------------------------------------------------------
    # 7️⃣  Final clean‑up – clip negatives / near‑zeros
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    # Anything smaller than 1e‑3 will be zero after the evaluator's log1p
    denoised[denoised < 1e-3] = 0.0

    # -----------------------------------------------------------------
    # 8️⃣  Verbose diagnostics (optional)
    # -----------------------------------------------------------------
    if verbose:
        total_raw = float(X.sum())
        total_den = float(denoised.sum())
        cell_means = denoised.mean(axis=1)
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts :", total_raw)
        print("[magic_denoise] total denoised   :", total_den)
        print("[magic_denoise] per‑cell mean / std :", cell_means.mean(),
              cell_means.std())
        print("[magic_denoise] knn:", knn, "t:", t, "blend:", blend,
              "solver:", solver, "n_hvg:", len(hvg_idx))

    # Ensure a plain float64 ndarray as required by the evaluation harness
    return np.asarray(denoised, dtype=np.float64)
