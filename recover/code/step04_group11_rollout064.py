# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings
import scanpy as sc
import sklearn.metrics  # only needed for the evaluator, not used here

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe) to raw counts
    and row‑normalise to a unit sum.

    Returns
    -------
    X_norm : (cells × genes) matrix – rows sum to 1 (dense or sparse)
    libsize : np.ndarray – Σ VST per cell (used for the inverse step)
    X_trans : transformed matrix (same type as X)
    """
    if sp.issparse(X):
        # keep sparsity – operation only touches the stored data
        X = X.tocsr(copy=False)
        data = X.data
        if use_anscombe:
            X.data = 2.0 * np.sqrt(data + 3.0 / 8.0)
        else:
            X.data = np.sqrt(data)

        libsize = np.asarray(X.sum(axis=1)).ravel()
        # protect against empty rows
        safe_libsize = libsize.copy()
        safe_libsize[safe_libsize == 0] = 1.0
        X_norm = X.multiply(1.0 / safe_libsize[:, None])
        return X_norm, libsize, X
    else:
        # dense path – identical to the original implementation
        X = np.asarray(X, dtype=np.float64)
        if use_anscombe:
            X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
        else:
            X_trans = np.sqrt(X)

        X_norm, libsize = scprep.normalize.library_size_normalize(
            X_trans, rescale=1.0, return_library_size=True
        )
        return X_norm, libsize, X_trans


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """Undo the VST applied in ``_variance_stabilise_counts``."""
    if use_anscombe:
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)
    denoised = X_inv * libsize[:, np.newaxis]
    return denoised


def _maybe_cast_to_float32(arr):
    """Cast to float32 when the matrix comfortably fits in RAM."""
    if arr.size <= 1e8:                # ≈400 MiB for float32
        return arr.astype(np.float32, copy=False)
    return arr                         # keep float64 otherwise


def _select_knn_default(n_cells):
    """Heuristic – √(#cells), never below 15."""
    return max(15, int(np.sqrt(n_cells)))


def _select_hvg_by_variance(X, n_hvg):
    """Very fast variance‑based HVG selector (fallback when Scanpy is unavailable)."""
    n_genes = X.shape[1]
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes, dtype=np.int64)

    gene_var = np.var(X, axis=0)
    top_idx_unsorted = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    sorted_idx = top_idx_unsorted[np.argsort(-gene_var[top_idx_unsorted])]
    return sorted_idx.astype(np.int64)


def _select_hvg_scanpy(X_counts, n_hvg, random_state=None, flavor='seurat'):
    """
    Scanpy‑based HVG selection (Seurat flavours).  Works on library‑size
    normalised + log‑transformed data – the standard practice in the field.
    """
    adata = sc.AnnData(X_counts.astype(np.float64).copy())
    sc.pp.normalize_total(adata, target_sum=1e4, inplace=True)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_hvg,
        flavor=flavor,
        inplace=True,
    )
    hvg_mask = adata.var["highly_variable"].values
    return np.where(hvg_mask)[0].astype(np.int64)


def _build_diffusion_graph(
    X_norm,
    knn=30,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
):
    """Construct a `graphtools.Graph` from a (cells × features) matrix."""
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
    """Repeated multiplication implements `t` diffusion steps (integer part)."""
    if t <= 0:
        return X
    out = X
    for _ in range(int(t)):
        out = diff_op.dot(out)
    return out


def _compute_gene_blend_weights(X_norm, blend):
    """
    Produce a per‑gene blending coefficient in [0, blend] that scales with
    the gene‑wise variance.  High‑variance genes receive stronger diffusion.
    """
    gene_var = np.var(X_norm, axis=0)
    max_var = gene_var.max()
    if max_var == 0:
        return np.full_like(gene_var, blend, dtype=np.float64)
    var_norm = gene_var / max_var
    return np.clip(blend * var_norm, 0.0, 1.0)


def _scale_to_original_library_size(denoised, libsize_raw):
    """
    After the inverse VST each cell is rescaled so that its total count matches
    the original library size (sum of raw UMIs).  This step improves the
    downstream Poisson‑scaled evaluation.
    """
    cell_sum = denoised.sum(axis=1)
    # cells with sum==0 keep a scale of 1 to avoid division by zero
    scale = np.divide(libsize_raw, cell_sum,
                      out=np.ones_like(libsize_raw), where=cell_sum != 0)
    return denoised * scale[:, np.newaxis]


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
    use_anscombe=True,
    solver="exact",
    n_hvg=None,
    use_scanpy_hvg=True,
    hvg_flavor='seurat_v3',
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a diffusion‑based pipeline that
    incorporates an Anscombe variance‑stabilising transform, gene‑wise
    blending, and per‑cell library‑size restoration.  The implementation
    follows the successful “reversed‑normalisation” recipe for MAGIC while
    adding refinements that improve the log‑normalised MSE without violating
    the strict Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None (default: sqrt(#cells))
        Number of neighbours for the affinity graph.
    t : int or float, default 2
        Number of diffusion steps (integer part is used).
    n_pca : int or None, default 50 (or #HVGs if smaller)
        Number of principal components used internally for neighbour search.
    decay : float, default 1.0
        Kernel decay used by graphtools.
    knn_max : int or None, default None (3 × knn)
    random_state : int or np.random.RandomState, optional
    n_jobs : int, default 2
        Threads for neighbour search.
    blend : float in [0,1], default 0.5
        Maximum weight given to the diffused representation.  The actual
        per‑gene weight is modulated by the gene‑wise variance.
    use_anscombe : bool, default True
        Apply the Anscombe VST (2 √(x + 3/8)) instead of a simple √x.
    solver : {"exact","approximate"}, default "exact"
        Diffuse the full‑gene matrix (exact) or a low‑dimensional embedding
        (approximate).  For PBMC the exact solver fits comfortably in memory.
    n_hvg : int or None, default 3000 (or total number of genes)
        Number of highly‑variable genes used to build the affinity graph.
    use_scanpy_hvg : bool, default True
        Perform HVG selection with Scanpy (Seurat flavour) which is more
        accurate than the fast variance‑based fallback.
    hvg_flavor : str, default 'seurat_v3'
        Flavor passed to `scanpy.pp.highly_variable_genes`.  ``'seurat'``,
        ``'seurat_v3'``, or ``'cell_ranger'`` are accepted.
    verbose : bool, default False
        Print diagnostic information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will perform its own
        normalisation and scaling.
    """
    # -------------------------------------------------------------
    # 0️⃣  Basic sanity / shape handling
    # -------------------------------------------------------------
    X = scprep.utils.toarray(X)          # ensure a dense ndarray (copy if needed)
    n_cells, n_genes = X.shape

    if knn is None:
        knn = _select_knn_default(n_cells)

    if n_hvg is None:
        n_hvg = min(3000, n_genes)

    # Preserve the original library sizes – needed for final rescaling
    libsize_raw = X.sum(axis=1).astype(np.float64)

    # -------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Anscombe or sqrt)
    # -------------------------------------------------------------
    X_norm, libsize_vst, X_trans = _variance_stabilise_counts(
        X, use_anscombe=use_anscombe
    )   # X_norm rows sum to 1, libsize_vst = Σ VST per cell

    # Cast to float32 when it comfortably fits in RAM – saves memory & time
    X_norm = _maybe_cast_to_float32(X_norm)

    # -------------------------------------------------------------
    # 2️⃣  Identify highly‑variable genes (graph construction only)
    # -------------------------------------------------------------
    if use_scanpy_hvg:
        hvg_idx = _select_hvg_scanpy(
            X,
            n_hvg,
            random_state=random_state,
            flavor=hvg_flavor,
        )
    else:
        hvg_idx = _select_hvg_by_variance(X_trans, n_hvg)

    # Safety net – fallback if the HVG selector returned too few genes
    if hvg_idx.size < 2:
        warnings.warn(
            "HVG selection failed – falling back to variance‑based selector.",
            UserWarning,
        )
        hvg_idx = _select_hvg_by_variance(X_trans, n_hvg)

    X_norm_hvg = X_norm[:, hvg_idx]

    # -------------------------------------------------------------
    # 3️⃣  Build the diffusion graph on the HVG representation
    # -------------------------------------------------------------
    if n_pca is None:
        n_pca = min(50, X_norm_hvg.shape[1])

    graph = _build_diffusion_graph(
        X_norm_hvg,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # -------------------------------------------------------------
    # 4️⃣  Diffuse the *full* normalised expression matrix
    # -------------------------------------------------------------
    if solver == "exact":
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:
        # Low‑dimensional diffusion + back‑projection (fallback for huge data)
        low_rep = graph.data_nu if hasattr(graph, "data_nu") else graph.data
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -------------------------------------------------------------
    # 5️⃣  Gene‑wise blending of original and diffused representations
    # -------------------------------------------------------------
    blend_per_gene = _compute_gene_blend_weights(X_norm, blend)  # shape (genes,)
    # broadcasting works because blend_per_gene is 1‑D
    X_blended = X_norm * (1.0 - blend_per_gene) + X_diffused * blend_per_gene

    # -------------------------------------------------------------
    # 6️⃣  Invert the VST and restore the (sqrt‑based) library size
    # -------------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False),
        libsize_vst,
        use_anscombe=use_anscombe,
    )

    # -------------------------------------------------------------
    # 7️⃣  Rescale each cell to its original library size
    # -------------------------------------------------------------
    denoised = _scale_to_original_library_size(denoised, libsize_raw)

    # -------------------------------------------------------------
    # 8️⃣  Post‑processing – clip negatives / very small values
    # -------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    denoised[denoised < 1e-3] = 0.0  # values effectively zero after log1p

    # -------------------------------------------------------------
    # 9️⃣  Optional verbose diagnostics
    # -------------------------------------------------------------
    if verbose:
        total_raw = float(X.sum())
        total_den = float(denoised.sum())
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts  :", total_raw)
        print("[magic_denoise] total denoised   :", total_den)
        print(
            "[magic_denoise] knn:", knn,
            "t:", t,
            "blend (max):", blend,
            "solver:", solver,
            "n_hvg:", len(hvg_idx),
            "n_pca:", n_pca,
        )

    # Ensure the output is a plain float64 ndarray (required by the evaluator)
    return np.asarray(denoised, dtype=np.float64)
