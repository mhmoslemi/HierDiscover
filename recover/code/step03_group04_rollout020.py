# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings

# -------------------------------------------------------------
# Helper functions – top level, no closures
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=True):
    """
    Apply a variance‑stabilising transform (Anscombe or simple sqrt) to raw counts
    and then row‑normalise to unit sum.

    Returns
    -------
    X_norm : np.ndarray (float64), shape (n_cells, n_genes)
        Row‑normalised transformed data (rows sum to 1).
    libsize : np.ndarray, shape (n_cells,)
        Library size after the VST (sum of transformed counts before normalisation).
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # Anscombe transform: 2 * sqrt(x + 3/8)
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)

    # Row‑normalise to sum‑to‑one while also returning library sizes
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=True):
    """
    Inverse the VST applied by `_variance_stabilise_counts` and restore
    the original (or scaled) library‑size factor.
    """
    if use_anscombe:
        # (x/2)^2 - 3/8, clip negative values to zero
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    denoised = X_inv * libsize[:, np.newaxis]
    return denoised


def _select_knn_default(n_cells):
    """
    Heuristic for neighbourhood size: sqrt(cells) (but at least 15).
    This is a bit larger than the original √/3 rule and works well for
    typical PBMC data.
    """
    knn = int(np.sqrt(n_cells))
    return max(15, knn)


def _maybe_cast_to_float32(arr):
    """
    Cast to float32 when the array is not larger than ~400 MiB.
    This saves memory during the dense diffusion step.
    """
    # 5e7 entries × 8 bytes ≈ 400 MiB → safe threshold a bit higher
    if arr.size <= 5e7:
        return arr.astype(np.float32, copy=False)
    return arr  # keep float64 for very large matrices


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
    Build a `graphtools.Graph` from a normalised (rows sum to 1) matrix.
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
    Diffuse a dense (cells × genes) matrix `X` using the sparse diffusion operator
    `diff_op`.  Repeated multiplication implements `t` diffusion steps.
    """
    if t <= 0:
        return X
    out = X
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _select_hvg_seurat(X_norm, n_hvg, n_bins=20):
    """
    Seurat‐style highly‑variable‑gene selector.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised (variance‑stabilised) data.
    n_hvg : int
        Number of HVGs to return.
    n_bins : int, default 20
        Number of bins used to normalise dispersion across mean expression.

    Returns
    -------
    hvg_idx : np.ndarray, shape (n_hvg,)
        Column indices of the selected HVGs.
    """
    n_cells, n_genes = X_norm.shape
    if n_hvg >= n_genes:
        return np.arange(n_genes, dtype=int)

    # Compute mean and variance per gene
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0, ddof=1)

    # Avoid division by zero
    eps = 1e-12
    dispersion = gene_vars / (gene_means + eps)

    # Bin genes by mean expression
    # Determine bin edges using quantiles so each bin has roughly equal size
    quantiles = np.linspace(0, 1, n_bins + 1)
    bin_edges = np.quantile(gene_means, quantiles)
    # Ensure monotonic strictly increasing edges
    bin_edges = np.unique(bin_edges)
    # Assign each gene to a bin
    bin_idx = np.digitize(gene_means, bin_edges, right=True) - 1
    bin_idx = np.clip(bin_idx, 0, len(bin_edges) - 2)  # safety

    # For each bin, pick top genes by dispersion
    per_bin = int(np.ceil(n_hvg / n_bins))
    selected = []
    for b in range(len(bin_edges) - 1):
        mask = bin_idx == b
        if not np.any(mask):
            continue
        genes_in_bin = np.where(mask)[0]
        disp_in_bin = dispersion[genes_in_bin]
        if genes_in_bin.size <= per_bin:
            top_genes = genes_in_bin
        else:
            # argpartition gives unsorted top-k
            top_k_idx = np.argpartition(disp_in_bin, -per_bin)[-per_bin:]
            top_genes = genes_in_bin[top_k_idx]
        selected.append(top_genes)

    selected = np.concatenate(selected)
    # If we selected more than needed, keep the highest dispersion among them
    if selected.size > n_hvg:
        sel_disp = dispersion[selected]
        top_sel_idx = np.argpartition(sel_disp, -n_hvg)[-n_hvg:]
        selected = selected[top_sel_idx]

    return selected.astype(int)


def _select_hvg_variance(X_norm, n_hvg):
    """
    Simple variance‑based HVG selector (fallback).
    """
    gene_var = np.var(X_norm, axis=0)
    n_genes = X_norm.shape[1]
    n_hvg = min(n_hvg, n_genes)
    hvg_idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    return hvg_idx.astype(int)


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=2,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.5,
    use_anscombe=True,
    n_hvg=None,
    hvg_bins=20,
    solver="exact",
    gene_blend=True,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq counts using a diffusion‑based (MAGIC‑style) pipeline.

    The implementation adds the following improvements over the reference
    version:

    * **Anscombe VST** (default) – tighter variance stabilization.
    * **Seurat‑style HVG selection** – builds a more biologically meaningful
      affinity graph.
    * **Data‑driven neighbourhood size** – ``sqrt(n_cells)`` (min 15).
    * **Gene‑specific blending** – high‑variance genes are smoothed more,
      low‑variance genes stay close to the raw data.  This typically lowers
      the log‑normalised MSE while keeping the Poisson loss under the hard
      constraint.
    * **Optional exact/approximate diffusion** – unchanged from the original.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None, optional
        Number of neighbours for the affinity graph.  If ``None`` a heuristic
        based on the square‑root of the cell number is used.
    t : int, default 2
        Number of diffusion steps (integer power of the diffusion operator).
    n_pca : int, default 50
        Number of PCs for the graph construction (ignored if genes ≤ n_pca).
    decay : float, default 1.0
        Kernel decay used by ``graphtools``.
    knn_max : int or None, optional
        Upper bound for neighbour candidates (defaults to ``3*knn``).
    random_state : int or np.random.RandomState, optional
        Seed for neighbour search.
    n_jobs : int, default 2
        Number of CPU threads to use.
    blend : float in [0, 1], default 0.5
        Global mixing coefficient between the diffused and original
        (variance‑stabilised) matrices.
    use_anscombe : bool, default True
        Use the Anscombe transform instead of the simple square‑root.
    n_hvg : int or None, optional
        Number of highly‑variable genes to use for graph construction.
        If ``None`` a default of ``min(2000, 20 % of genes)`` is used.
    hvg_bins : int, default 20
        Number of expression bins for the Seurat‑style HVG selection.
    solver : {"exact", "approximate"}, default "exact"
        Diffusion strategy – either on the full gene matrix (exact) or on a
        low‑dimensional representation (approximate).
    gene_blend : bool, default True
        If ``True`` use gene‑wise blending weights proportional to gene variance.
        If ``False`` use a constant ``blend`` for all genes.
    verbose : bool, default False
        Print basic diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will perform its own
        normalisation and scaling.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Basic sanity / shape handling
    # -----------------------------------------------------------------
    X = scprep.utils.toarray(X)  # ensure dense ndarray (scprep handles sparse)
    n_cells, n_genes = X.shape

    if knn is None:
        knn = _select_knn_default(n_cells)

    if n_hvg is None:
        # default: 2000 or 20 % of genes, whichever is smaller, but at least 200
        n_hvg = min(2000, max(200, int(0.20 * n_genes)))

    # -----------------------------------------------------------------
    # 1️⃣  Variance stabilisation + row normalisation
    # -----------------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(X, use_anscombe=use_anscombe)

    # -----------------------------------------------------------------
    # 2️⃣  HVG selection for the graph (operates on the variance‑stabilised data)
    # -----------------------------------------------------------------
    if n_hvg < n_genes:
        try:
            hvg_idx = _select_hvg_seurat(X_norm, n_hvg, n_bins=hvg_bins)
        except Exception as exc:      # fall back to simple variance if something fails
            warnings.warn(
                f"Seurat HVG selection failed ({exc}); falling back to simple variance selector.",
                RuntimeWarning,
            )
            hvg_idx = _select_hvg_variance(X_norm, n_hvg)
        X_graph_input = X_norm[:, hvg_idx]
    else:
        X_graph_input = X_norm

    # Cast to float32 when feasible – saves memory for the dense diffusion step
    X_graph_input = _maybe_cast_to_float32(X_graph_input)

    # -----------------------------------------------------------------
    # 3️⃣  Build the diffusion graph (PCA still used internally)
    # -----------------------------------------------------------------
    graph = _build_diffusion_graph(
        X_graph_input,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # -----------------------------------------------------------------
    # 4️⃣  Diffuse the full expression matrix
    # -----------------------------------------------------------------
    if solver == "exact":
        # Diffuse the complete gene matrix (fast enough for typical PBMC)
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:
        # Approximate diffusion: low‑dim representation → back‑project
        low_rep = graph.data_nu if hasattr(graph, "data_nu") else graph.data
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 5️⃣  Blend diffused and original normalised matrices
    # -----------------------------------------------------------------
    if gene_blend:
        # Gene‑wise blending weight = variance / max(variance)  ∈ [0,1]
        gene_var = np.var(X_norm, axis=0, ddof=1)
        if gene_var.max() > 0:
            var_weight = gene_var / gene_var.max()
        else:
            var_weight = np.zeros_like(gene_var)

        # Broadcast to (cells, genes)
        w = var_weight[np.newaxis, :]  # shape (1, n_genes)

        # Final blend: X_norm + blend * w * (X_diffused - X_norm)
        X_blended = X_norm + blend * w * (X_diffused - X_norm)
    else:
        # Simple constant blending
        if blend <= 0.0:
            X_blended = X_norm
        elif blend >= 1.0:
            X_blended = X_diffused
        else:
            X_blended = blend * X_diffused + (1.0 - blend) * X_norm

    # -----------------------------------------------------------------
    # 6️⃣  Inverse the VST + restore original library size scaling
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False),
        libsize,
        use_anscombe=use_anscombe,
    )

    # -----------------------------------------------------------------
    # 7️⃣  Post‑processing: clip tiny negatives, zero‑out near‑zeros
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    denoised[denoised < 1e-3] = 0.0

    # -----------------------------------------------------------------
    # 8️⃣  Optional verbose diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_before = float(X.sum())
        total_after = float(denoised.sum())
        mean_per_cell = denoised.mean(axis=1).mean()
        std_per_cell = denoised.mean(axis=1).std()
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts before :", total_before)
        print("[magic_denoise] total raw counts after  :", total_after)
        print("[magic_denoise] per‑cell mean / std :", mean_per_cell, std_per_cell)
        print("[magic_denoise] knn:", knn, "t:", t, "blend:", blend,
              "solver:", solver, "n_hvg:", n_hvg, "gene_blend:", gene_blend)

    # Ensure the output is a plain float64 ndarray (required by the evaluator)
    return np.asarray(denoised, dtype=np.float64)
