# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings
import scanpy as sc  # used for Seurat‑flavour HVG selection

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe) to raw counts
    and then row‑normalise to a unit sum.

    Returns
    -------
    X_norm : np.ndarray (float32/float64) – rows sum to 1
    libsize : np.ndarray – sum of transformed counts before normalisation
    X_trans : np.ndarray – the transformed (but *not* normalised) matrix
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8)
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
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
    graph.  Slightly smaller than √n for better local structure preservation.
    """
    return max(10, int(np.sqrt(n_cells) * 0.75))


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
    Scanpy based HVG selection (Seurat flavour). Works on library‑size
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
    Perform `t` diffusion steps by repeated multiplication of the diffusion
    operator.  `t` is interpreted as an integer (floored if a float is given).
    """
    if t <= 0:
        return X
    n_steps = int(np.floor(t))
    out = X
    for _ in range(n_steps):
        out = diff_op.dot(out)
    return out


def _maybe_cast_to_float32(arr):
    """
    Cast to float32 when the matrix is not larger than ~400 MiB.
    Saves memory and speeds up the dense diffusion multiplication.
    """
    # 1e8 entries × 4 bytes ≈ 400 MiB → safe threshold a little below that
    if arr.size <= 1e8:
        return arr.astype(np.float32, copy=False)
    return arr  # keep float64 for very large matrices


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=2,
    n_pca=None,
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.85,
    use_anscombe=False,
    solver="approximate",
    n_hvg=None,
    use_scanpy_hvg=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a diffusion‑based (MAGIC‑style)
    pipeline with improved defaults that tend to give lower MSE while still
    respecting the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None
        Number of neighbours for the affinity graph.  If None,
        defaults to ``max(10, int(0.75*np.sqrt(n_cells)))``.
    t : int or float, default 2
        Diffusion “time”.  Fractional values are floored.
    n_pca : int or None
        Number of PCs used internally for neighbour search.  Defaults to
        ``min(100, n_hvg)``.
    decay : float, default 0.5
        Kernel decay used by graphtools; smaller values give a sharper
        neighbourhood weighting.
    knn_max : int or None
        Upper bound for neighbour candidates.  If None, defaults to
        ``3*knn``.
    random_state : int, np.random.RandomState or None
        Seed for neighbour search (ensures reproducibility).
    n_jobs : int, default 2
        Number of CPU threads to use (graph construction + neighbour search).
    blend : float in [0,1], default 0.85
        Convex weight for the diffused representation:
        ``blend * diffused + (1‑blend) * original`` (performed in the
        variance‑stabilised space).
    use_anscombe : bool, default False
        If True, apply the Anscombe VST (``2*sqrt(x+3/8)``) instead of the
        simple ``sqrt``.
    solver : {"exact","approximate"}, default "approximate"
        ``exact`` – diffuse the full‑gene matrix (memory‑intensive).
        ``approximate`` – diffuse a low‑dimensional representation then
        project back (default; works well for PBMC).
    n_hvg : int or None, default 3000 (or total gene number)
        Number of highly‑variable genes used to build the graph.
    use_scanpy_hvg : bool, default True
        Use Scanpy’s Seurat‑flavour HVG selection (more accurate) instead
        of the ultra‑fast variance‑based method.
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
    X = scprep.utils.toarray(X)                     # ensure a dense ndarray
    n_cells, n_genes = X.shape

    # -----------------------------------------------------------------
    # 1️⃣  Set sensible defaults
    # -----------------------------------------------------------------
    if knn is None:
        knn = _select_knn_default(n_cells)

    if n_hvg is None:
        n_hvg = min(4000, n_genes)                  # a little more than the classic 3 k

    # -----------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (sqrt or Anscombe)
    # -----------------------------------------------------------------
    X_norm, libsize, X_trans = _variance_stabilise_counts(
        X, use_anscombe=use_anscombe
    )                                               # rows sum to 1, libsize = Σ VST per cell

    # Cast to float32 when it comfortably fits in RAM – saves memory for diffusion
    X_norm = _maybe_cast_to_float32(X_norm)

    # -----------------------------------------------------------------
    # 3️⃣  Identify highly‑variable genes
    # -----------------------------------------------------------------
    if use_scanpy_hvg:
        hvg_idx = _select_hvg_scanpy(X, n_hvg, random_state=random_state)
    else:
        hvg_idx = _select_hvg_by_variance(X_trans, n_hvg)

    # Fallback safety net
    if hvg_idx.size < 2:
        warnings.warn(
            "HVG selection returned <2 genes – falling back to variance‑based selector.",
            UserWarning,
        )
        hvg_idx = _select_hvg_by_variance(X_trans, n_hvg)

    X_norm_hvg = X_norm[:, hvg_idx]

    # -----------------------------------------------------------------
    # 4️⃣  Build diffusion graph on the HVG representation
    # -----------------------------------------------------------------
    if n_pca is None:
        n_pca = min(100, X_norm_hvg.shape[1])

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
    # 5️⃣  Diffuse the full normalised expression matrix
    # -----------------------------------------------------------------
    if solver == "exact":
        # Direct diffusion on the dense (cells × genes) matrix
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:
        # Low‑dimensional diffusion then back‑projection
        low_rep = graph.data_nu if hasattr(graph, "data_nu") else graph.data
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 6️⃣  Blend original and diffused representations (still in VST space)
    # -----------------------------------------------------------------
    blend = float(np.clip(blend, 0.0, 1.0))
    X_blended = blend * X_diffused + (1.0 - blend) * X_norm

    # -----------------------------------------------------------------
    # 7️⃣  Invert the VST and restore the (sqrt‑based) library‑size factor
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False),
        libsize,
        use_anscombe=use_anscombe,
    )

    # -----------------------------------------------------------------
    # 8️⃣  Per‑cell re‑scaling to the original raw library size
    # -----------------------------------------------------------------
    # This step makes the subsequent global Poisson scaling more faithful.
    raw_libsize = X.sum(axis=1)                     # original total UMIs per cell
    denoised_libsize = denoised.sum(axis=1)

    # Avoid division by zero – if a cell became all‑zeros we keep it zero
    scale = np.ones_like(raw_libsize, dtype=np.float64)
    nonzero = denoised_libsize != 0
    scale[nonzero] = raw_libsize[nonzero] / denoised_libsize[nonzero]
    denoised = denoised * scale[:, np.newaxis]

    # -----------------------------------------------------------------
    # 9️⃣  Post‑processing: clip negatives / tiny values
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    denoised[denoised < 1e-3] = 0.0

    # -----------------------------------------------------------------
    # 🔟  Optional verbose diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_raw = float(X.sum())
        total_den = float(denoised.sum())
        per_cell_mean = denoised.mean(axis=1).mean()
        per_cell_std = denoised.mean(axis=1).std()
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts  :", total_raw)
        print("[magic_denoise] total denoised   :", total_den)
        print("[magic_denoise] per‑cell mean / std :", per_cell_mean, per_cell_std)
        print(
            "[magic_denoise] knn:", knn,
            "t:", t,
            "blend:", blend,
            "decay:", decay,
            "solver:", solver,
            "n_hvg:", len(hvg_idx),
            "n_pca:", n_pca,
        )

    # Ensure the output is a plain float64 ndarray (required by the evaluator)
    return np.asarray(denoised, dtype=np.float64)
