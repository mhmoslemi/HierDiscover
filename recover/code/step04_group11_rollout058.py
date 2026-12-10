# -------------------------------------------------------------
# Imports (allowed libraries)
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings
import scanpy as sc  # HVG selection

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe) to raw counts
    and then row‑normalise to a unit sum.

    Returns
    -------
    X_norm   : np.ndarray (float) – rows sum to 1
    libsize  : np.ndarray      – per‑cell sum of the transformed counts
    X_trans  : np.ndarray      – transformed (but *not* normalised) matrix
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
    (sqrt‑/Anscombe‑based) library size.
    """
    if use_anscombe:
        # (x/2)^2 - 3/8  ; clip negatives that may appear from rounding
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    denoised = X_inv * libsize[:, np.newaxis]
    return denoised


def _select_knn_default_small(n_cells):
    """
    For large data sets a smaller neighbourhood (≈30) works better.
    Use sqrt(n_cells) only when the dataset is tiny.
    """
    sqrt_n = int(np.sqrt(n_cells))
    return sqrt_n if sqrt_n < 30 else 30


def _default_n_hvg(n_genes):
    """
    Choose a sensible number of HVGs:
    * at least 2 000 genes,
    * at most 5 000 genes,
    * otherwise ~20 % of the transcriptome.
    """
    if n_genes <= 2000:
        return n_genes
    return min(5000, max(2000, int(0.20 * n_genes)))


def _select_hvg_scanpy(X_counts, n_hvg, random_state=None):
    """
    Scanpy’s Seurat flavour HVG selection.  Works on library‑size
    normalised + log‑transformed data (the de‑facto standard in the field).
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


def _maybe_cast_to_float32(arr):
    """
    Cast to float32 when the matrix is not larger than ~400 MiB.
    This saves memory (and a bit of time) during the dense diffusion multiplication.
    """
    if arr.size <= 1e8:      # 1e8 * 4 bytes ≈ 400 MiB
        return arr.astype(np.float32, copy=False)
    return arr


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
    Repeated multiplication implements `t` diffusion steps.
    Works for integer `t`.  For non‑integer `t` the caller can fall back to
    the approximate solver (low‑dimensional diffusion + back‑projection).
    """
    if t <= 0:
        return X
    out = X
    for _ in range(int(t)):
        out = diff_op.dot(out)
    return out


# -------------------------------------------------------------
# Improved MAGIC‑style denoising
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=3,
    n_pca=None,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.8,
    use_anscombe=True,
    solver="exact",
    n_hvg=None,
    use_scanpy_hvg=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a diffusion‑based (MAGIC‑style)
    pipeline with heuristics that improve the log‑normalised MSE while
    respecting the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None, default = min(30, sqrt(n_cells))
        Number of neighbours for the affinity graph.
    t : int or float, default 3
        Number of diffusion steps.
    n_pca : int or None, default 50 (or #HVGs if smaller)
        Number of principal components used internally for neighbour search.
    decay : float, default 1.0
        Kernel decay used by graphtools.
    knn_max : int or None, default None (=> 3*knn)
        Upper bound for neighbour candidates.
    random_state : int or np.random.RandomState, optional
        Seed for neighbour search.
    n_jobs : int, default 2
        Number of CPU threads to use (graph construction and neighbour search).
    blend : float in [0,1], default 0.8
        Convex weight for the diffused representation:
        ``blend * diffused + (1‑blend) * original``.
    use_anscombe : bool, default True
        If True, apply the Anscombe VST (2 √(x+3/8)) instead of the simple √x.
        This is a more accurate variance stabiliser for Poisson data.
    solver : {"exact","approximate"}, default "exact"
        ``exact`` – diffuse the full‑gene matrix (fast enough for the PBMC set).
        ``approximate`` – diffuse a low‑dimensional representation then project back.
    n_hvg : int or None, default ~20 % of genes (min 2 000, max 5 000)
        Number of highly‑variable genes used to build the graph.
    use_scanpy_hvg : bool, default True
        Use Scanpy’s Seurat‑flavour HVG selection (more accurate) instead of
        the ultra‑fast variance‑based method.
    verbose : bool, default False
        Print diagnostic information.
    **kwargs
        Additional unused arguments (kept for API compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will perform its own
        normalisation and scaling.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Basic sanity / shape handling
    # -----------------------------------------------------------------
    X = scprep.utils.toarray(X)                # ensure dense ndarray
    n_cells, n_genes = X.shape

    # -----------------------------------------------------------------
    # 1️⃣  Determine sensible defaults
    # -----------------------------------------------------------------
    if knn is None:
        knn = _select_knn_default_small(n_cells)

    if n_hvg is None:
        n_hvg = _default_n_hvg(n_genes)

    # -----------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe or simple sqrt)
    # -----------------------------------------------------------------
    X_norm, libsize, X_trans = _variance_stabilise_counts(
        X, use_anscombe=use_anscombe
    )                           # X_norm rows sum to 1, libsize = Σ VST per cell

    # Cast to float32 when it comfortably fits in RAM – saves memory for diffusion
    X_norm = _maybe_cast_to_float32(X_norm)

    # -----------------------------------------------------------------
    # 3️⃣  Identify highly‑variable genes (HVGs)
    # -----------------------------------------------------------------
    if use_scanpy_hvg:
        hvg_idx = _select_hvg_scanpy(X, n_hvg, random_state=random_state)
    else:
        hvg_idx = _select_hvg_by_variance(X_trans, n_hvg)

    # Fallback in the unlikely event Scanpy returns <2 genes
    if hvg_idx.size < 2:
        warnings.warn(
            "HVG selection returned <2 genes – falling back to variance‑based selector.",
            UserWarning,
        )
        hvg_idx = _select_hvg_by_variance(X_trans, n_hvg)

    # Sub‑set the normalised data to those HVGs for graph construction
    X_norm_hvg = X_norm[:, hvg_idx]

    # -----------------------------------------------------------------
    # 4️⃣  Graph construction on the HVG space
    # -----------------------------------------------------------------
    if n_pca is None:
        n_pca = min(50, X_norm_hvg.shape[1])   # generous but not wasteful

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
    # 5️⃣  Diffuse the *full* normalised expression matrix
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
    # 6️⃣  Blend original and diffused representations
    # -----------------------------------------------------------------
    blend = float(np.clip(blend, 0.0, 1.0))
    if blend <= 0.0:
        X_blended = X_norm
    elif blend >= 1.0:
        X_blended = X_diffused
    else:
        X_blended = blend * X_diffused + (1.0 - blend) * X_norm

    # -----------------------------------------------------------------
    # 7️⃣  Invert the VST and restore the (Anscombe/√) library‑size factor
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False),
        libsize,
        use_anscombe=use_anscombe,
    )

    # -----------------------------------------------------------------
    # 8️⃣  Post‑processing: clip negatives / tiny values
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    # Anything below 1e‑3 is effectively zero after the downstream log1p
    denoised[denoised < 1e-3] = 0.0

    # -----------------------------------------------------------------
    # 9️⃣  Optional verbose diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_raw = float(X.sum())
        total_denoised = float(denoised.sum())
        per_cell_means = denoised.mean(axis=1)
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] knn:", knn, "t:", t, "blend:", blend)
        print("[magic_denoise] HVGs:", len(hvg_idx), "n_pca:", n_pca, "decay:", decay)
        print("[magic_denoise] total raw counts:", total_raw)
        print("[magic_denoise] total denoised counts:", total_denoised)
        print("[magic_denoise] per‑cell mean ‑‑> %.2f ± %.2f" %
              (per_cell_means.mean(), per_cell_means.std()))

    # Ensure a plain float64 ndarray (required by the evaluator)
    return np.asarray(denoised, dtype=np.float64)
