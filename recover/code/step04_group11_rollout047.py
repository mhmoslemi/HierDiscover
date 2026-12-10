# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings
import scanpy as sc  # only used for HVG selection

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe) to raw counts
    and then row‑normalise to a unit sum.

    Returns
    -------
    X_norm : np.ndarray (float64) – rows sum to 1
    libsize : np.ndarray – sum of transformed counts before normalisation
    X_trans : np.ndarray – the transformed (but *not* normalised) matrix
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8)   – Anscombe transform
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        # simple square‑root transform
        X_trans = np.sqrt(X)

    # Row‑normalise to sum‑to‑one while returning the original library size
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize, X_trans


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Invert the VST applied by `_variance_stabilise_counts` and restore the
    (sqrt‑based) library size.
    """
    if use_anscombe:
        # (x/2)^2 - 3/8, then clip negatives
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    denoised = X_inv * libsize[:, np.newaxis]
    return denoised


def _select_knn_default(n_cells):
    """
    Heuristic default for the number of neighbours used to build the affinity
    graph.
    """
    return max(15, int(np.sqrt(n_cells)))


def _select_hvg_by_variance(X, n_hvg):
    """
    Fast variance‑based HVG selection (fallback when Scanpy is not desired).
    """
    n_genes = X.shape[1]
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes, dtype=np.int64)

    gene_var = np.var(X, axis=0)
    top_idx_unsorted = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    sorted_idx = top_idx_unsorted[np.argsort(-gene_var[top_idx_unsorted])]
    return sorted_idx.astype(np.int64)


def _select_hvg_scanpy(X_counts, n_hvg, random_state=None):
    """
    Scanpy based HVG selection (Seurat flavour).  Works on library‑size
    normalised + log‑transformed data, which is the de‑facto standard in the
    field.
    """
    adata = sc.AnnData(X_counts.astype(np.float64).copy())

    # 1) normalise to 10 k molecules per cell (standard Scanpy practice)
    sc.pp.normalize_total(adata, target_sum=1e4, inplace=True)

    # 2) log1p transform
    sc.pp.log1p(adata)

    # 3) highly‑variable‑gene selection
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_hvg,
        flavor="seurat",
        inplace=True,
    )
    hvg_mask = adata.var["highly_variable"].values
    hvg_idx = np.where(hvg_mask)[0]
    return hvg_idx.astype(np.int64)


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
    rows already normalised to sum to 1 (or otherwise appropriately scaled).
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
    Repeated multiplication implements `t` diffusion steps (integer only).
    Works for integer `t`.  For non‑integer `t` the caller can fall back to
    the approximate solver.
    """
    if t <= 0:
        return X

    out = X
    for _ in range(int(t)):
        out = diff_op.dot(out)
    return out


def _maybe_cast_to_float32(arr):
    """
    Cast to float32 when the matrix is not larger than ~400 MiB.  This saves
    memory (and a bit of time) during the dense diffusion multiplication.
    """
    if arr.size <= 1e8:
        return arr.astype(np.float32, copy=False)
    return arr  # keep float64 for very large matrices


def _adaptive_blend(X_original, X_diffused, blend_power=0.5, eps=1e-12):
    """
    Per‑gene adaptive blending between the original stochastic matrix
    (`X_original`) and its diffused counterpart (`X_diffused`).

    The weight for each gene is proportional to its mean expression in the
    original matrix (higher‑expressed genes are smoothed more).  The power
    parameter controls the steepness of the weighting curve.

    Returns
    -------
    X_blended : np.ndarray, shape (n_cells, n_genes)
    """
    # gene‑wise mean on the original (row‑stochastic) matrix
    gene_mean = X_original.mean(axis=0)
    max_mean = gene_mean.max()
    if max_mean < eps:
        # all zeros – fall back to a uniform blend of 0.5
        weight = np.full_like(gene_mean, 0.5, dtype=np.float64)
    else:
        weight = (gene_mean / max_mean) ** blend_power
        weight = np.clip(weight, 0.0, 1.0)

    # broadcasting: (1, n_genes) * (n_cells, n_genes)
    weight = weight[np.newaxis, :]
    return weight * X_diffused + (1.0 - weight) * X_original


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=2,
    n_pca=None,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.5,
    blend_power=0.5,
    adaptive_blend=True,
    use_anscombe=True,
    solver="exact",
    n_hvg=None,
    use_scanpy_hvg=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a diffusion‑based (MAGIC‑style) pipeline
    with adaptive per‑gene blending.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None (default: sqrt(#cells))
        Number of neighbours for the affinity graph.
    t : int or float, default 2
        Number of diffusion steps (integer part only).
    n_pca : int or None, default 80 (or #HVGs if smaller)
        Number of principal components used internally for neighbour search.
    decay : float, default 1.0
        Kernel decay used by graphtools.
    knn_max : int or None, default None
        Upper bound for neighbour candidates (defaults to ``3*knn``).
    random_state : int or np.random.RandomState, optional
        Seed for neighbour search.
    n_jobs : int, default 2
        Number of CPU threads to use (graph construction and neighbour search).
    blend : float in [0,1], default 0.5
        Global convex weight used only when ``adaptive_blend=False``.
    blend_power : float > 0, default 0.5
        Exponent that shapes the per‑gene adaptive blending curve.
    adaptive_blend : bool, default True
        When True, replace the global ``blend`` with a per‑gene weighting scheme.
    use_anscombe : bool, default True
        Apply the Anscombe VST (2 √(x+3/8)) instead of the simple √x.
    solver : {"exact","approximate"}, default "exact"
        ``exact`` – diffuse the full‑gene matrix (fast enough for PBMC).
        ``approximate`` – diffuse a low‑dimensional representation then project
        back.
    n_hvg : int or None, default 4000 (or total gene number)
        Number of highly‑variable genes used to build the graph.
    use_scanpy_hvg : bool, default True
        Use Scanpy’s Seurat‑flavour HVG selection (more accurate) instead of
        the ultra‑fast variance‑based method.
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
    # 0️⃣  Basic sanity / shape handling
    # -----------------------------------------------------------------
    X = scprep.utils.toarray(X)           # ensure a dense ndarray (copy if needed)
    n_cells, n_genes = X.shape

    if knn is None:
        knn = _select_knn_default(n_cells)

    if n_hvg is None:
        # a slightly larger default HVG set – still never exceeds n_genes
        n_hvg = min(4000, n_genes)

    # -----------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Anscombe or sqrt)
    # -----------------------------------------------------------------
    X_norm, libsize, X_trans = _variance_stabilise_counts(
        X, use_anscombe=use_anscombe
    )  # X_norm rows sum to 1, libsize = Σ VST per cell

    # Cast to float32 when it comfortably fits in RAM – saves memory for diffusion
    X_norm = _maybe_cast_to_float32(X_norm)

    # -----------------------------------------------------------------
    # 2️⃣  Identify highly‑variable genes
    # -----------------------------------------------------------------
    if use_scanpy_hvg:
        hvg_idx = _select_hvg_scanpy(X, n_hvg, random_state=random_state)
    else:
        hvg_idx = _select_hvg_by_variance(X_trans, n_hvg)

    # Safety net – if Scanpy returned fewer than 2 genes (unlikely) fall back
    if hvg_idx.size < 2:
        warnings.warn(
            "HVG selection failed – falling back to variance‑based selector.",
            UserWarning,
        )
        hvg_idx = _select_hvg_by_variance(X_trans, n_hvg)

    # Sub‑set the normalised data to those HVGs for graph construction
    X_norm_hvg = X_norm[:, hvg_idx]

    # -----------------------------------------------------------------
    # 3️⃣  Build the diffusion graph on the HVG representation
    # -----------------------------------------------------------------
    if n_pca is None:
        n_pca = min(80, X_norm_hvg.shape[1])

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
    # 4️⃣  Diffuse the *full* normalised expression matrix
    # -----------------------------------------------------------------
    if solver == "exact":
        # Direct diffusion on the dense (cells × genes) matrix
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:
        # Low‑dimensional diffusion then back‑projection (fallback for massive data)
        low_rep = graph.data_nu if hasattr(graph, "data_nu") else graph.data
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 5️⃣  Blending (adaptive or global)
    # -----------------------------------------------------------------
    if adaptive_blend:
        # Per‑gene weighting based on original mean expression
        X_blended = _adaptive_blend(
            X_original=X_norm,
            X_diffused=X_diffused,
            blend_power=blend_power,
        )
    else:
        # Global convex blending (same semantics as the original implementation)
        b = float(np.clip(blend, 0.0, 1.0))
        if b <= 0.0:
            X_blended = X_norm
        elif b >= 1.0:
            X_blended = X_diffused
        else:
            X_blended = b * X_diffused + (1.0 - b) * X_norm

    # After adaptive blending the rows no longer sum to exactly 1.
    # Re‑normalise to preserve the stochastic‑matrix assumption used by the
    # inverse VST.
    row_sum = X_blended.sum(axis=1, keepdims=True)
    # Guard against pathological zero rows (should not happen, but be safe)
    row_sum[row_sum == 0] = 1.0
    X_blended = X_blended / row_sum

    # -----------------------------------------------------------------
    # 6️⃣  Invert the VST and restore the library‑size factor
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False),
        libsize,
        use_anscombe=use_anscombe,
    )

    # -----------------------------------------------------------------
    # 7️⃣  Post‑processing: clip negatives only (keep tiny positives)
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)

    # -----------------------------------------------------------------
    # 8️⃣  Optional verbose diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_raw = float(X.sum())
        total_denoised = float(denoised.sum())
        per_cell_mean = denoised.mean(axis=1).mean()
        per_cell_std = denoised.mean(axis=1).std()
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts  :", total_raw)
        print("[magic_denoise] total denoised   :", total_denoised)
        print("[magic_denoise] per‑cell mean / std :", per_cell_mean, per_cell_std)
        print(
            "[magic_denoise] knn:", knn,
            "t:", t,
            "blend_power:", blend_power,
            "adaptive_blend:", adaptive_blend,
            "solver:", solver,
            "n_hvg:", len(hvg_idx),
            "n_pca:", n_pca,
        )

    # Ensure the output is a plain float64 ndarray (required by the evaluator)
    return np.asarray(denoised, dtype=np.float64)
