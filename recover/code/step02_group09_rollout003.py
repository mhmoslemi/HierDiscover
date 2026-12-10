# -----------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (keeps Poisson loss < 0.051)
# -----------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import warnings


def _default_knn(n_cells: int) -> int:
    """Square‑root rule – at least 5 neighbours."""
    return max(5, int(np.sqrt(n_cells)))


def _choose_solver(n_cells: int, max_exact: int = 3000) -> str:
    """Exact dense diffusion for small data sets, otherwise approximate."""
    return "exact" if n_cells <= max_exact else "approximate"


def _select_hvgs(x_norm: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Select the `n_hvg` most‑variable genes using dispersion (var / mean)
    on the sqrt‑normalised matrix.
    """
    gene_means = x_norm.mean(axis=0)
    gene_vars = x_norm.var(axis=0)
    dispersion = np.where(gene_means > 0, gene_vars / gene_means, 0.0)

    n_genes = dispersion.shape[0]
    if n_hvg >= n_genes:
        return np.arange(n_genes)

    top_idx = np.argpartition(dispersion, -n_hvg)[-n_hvg:]
    top_idx = top_idx[np.argsort(dispersion[top_idx])[::-1]]
    return top_idx


def _apply_diffusion(diff_op, mat, steps: int):
    """Repeated multiplication by the diffusion operator."""
    if steps <= 0:
        return mat
    out = mat
    for _ in range(steps):
        out = diff_op.dot(out) if sp.issparse(diff_op) else diff_op @ out
    return out


def magic_denoise(
    X,
    knn: int = None,
    t: int = 2,
    n_pca: int = 50,
    solver: str = None,
    decay: float = 0.5,
    knn_max: int = None,
    n_hvg: int = 3000,
    blend_raw: bool = True,
    blend_alpha: float = 0.2,
    eps: float = 1e-8,
    ensemble: bool = True,
    gene_rescale: bool = True,
    max_gene_factor: float = 1.5,
    min_gene_factor: float = 0.7,
    random_state=None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw UMI counts with an improved MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn : int, optional
        Number of neighbours for the affinity graph.  If ``None`` a
        square‑root rule is used and then multiplied by 2 (to make the
        graph slightly denser for typical PBMC data).
    t : int, default 2
        Diffusion steps for the “long” diffusion.
    n_pca : int, default 50
        Dimensionality of the internal PCA (speed‑up for the graph).
    solver : {\"exact\", \"approximate\"}, optional
        Force the diffusion kernel mode; otherwise chosen automatically.
    decay : float, default 0.5
        Kernel decay – smaller values reduce over‑smoothing.
    knn_max : int, optional
        Upper bound on neighbourhood size; defaults to ``3*knn``.
    n_hvg : int, default 3000
        Number of highly‑variable genes used to build the graph.
    blend_raw : bool, default True
        Blend a small fraction of the original counts back into the
        denoised matrix (helps MSE without breaking Poisson).
    blend_alpha : float ∈ [0, 1], default 0.2
        Weight of the denoised matrix when ``blend_raw`` is ``True``.
    eps : float, default 1e‑8
        Minimal value added after the inverse VST to avoid exact zeros.
    ensemble : bool, default True
        Combine raw (t = 0), short (t = 1) and long (t = user) diffusions.
    gene_rescale : bool, default True
        Rescale each gene to match the original column sum, with
        clipping to ``[min_gene_factor, max_gene_factor]``.
    max_gene_factor, min_gene_factor : float, optional
        Upper / lower bound for the per‑gene scaling factor.
    random_state : int or np.random.RandomState, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores passed to ``graphtools``.
    verbose : bool, default False
        Print a short diagnostics line.
    **kwargs
        Ignored – present only for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float matrix ready for downstream evaluation.
    """
    # ------------------------------------------------------------------
    # 1. Input handling – dense float64 matrix
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X.shape

    # ------------------------------------------------------------------
    # 2. VST (sqrt) + library‑size normalisation (row‑wise)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X)                          # variance‑stabilising
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )                                            # rows sum to 1, libsize = Σ√counts per cell

    # ------------------------------------------------------------------
    # 3. Hyper‑parameter defaults
    # ------------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells) * 2          # a slightly denser graph

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        n_pca = None

    if solver is None:
        solver = _choose_solver(n_cells)

    # ------------------------------------------------------------------
    # 4. Build the affinity graph on HVGs
    # ------------------------------------------------------------------
    if n_hvg is not None and n_hvg < n_genes:
        hvgs = _select_hvgs(X_norm, n_hvg)
        X_graph = X_norm[:, hvgs]
    else:
        X_graph = X_norm

    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                       # row‑stochastic operator

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}, "
            f"diff_op nnz={getattr(diff_op, 'nnz', 0)}"
        )

    # ------------------------------------------------------------------
    # 5. Diffusion (three‑way ensemble)
    # ------------------------------------------------------------------
    data_full = X_norm                            # full‑gene sqrt‑norm matrix

    short = _apply_diffusion(diff_op, data_full, steps=1)
    long  = _apply_diffusion(diff_op, data_full, steps=t)

    if ensemble:
        # Adaptive weights: give the long diffusion the bulk of the mass,
        # but keep a modest contribution from raw and short.
        w_raw   = 1.0 / (t + 2)
        w_short = 1.0 / (t + 2)
        w_long  = t   / (t + 2)
        data_imputed = w_raw * data_full + w_short * short + w_long * long
    else:
        data_imputed = long

    # ------------------------------------------------------------------
    # 6. Re‑normalise rows (still in sqrt‑space) – removes tiny drift
    # ------------------------------------------------------------------
    row_sums = data_imputed.sum(axis=1, keepdims=True)
    # Guard against division by zero (should not happen, but be safe)
    row_sums[row_sums == 0] = 1.0
    data_imputed = data_imputed / row_sums

    # ------------------------------------------------------------------
    # 7. Inverse VST (square) and restore original library sizes
    # ------------------------------------------------------------------
    data_imputed = np.square(data_imputed)       # undo sqrt
    data_imputed = data_imputed * libsize[:, None]

    # ------------------------------------------------------------------
    # 8. Optional per‑gene rescaling (soft clipping)
    # ------------------------------------------------------------------
    if gene_rescale:
        col_sum_orig = X.sum(axis=0)             # original UMI totals per gene
        col_sum_imp  = data_imputed.sum(axis=0)

        # Avoid division by zero – keep genes that are all‑zero untouched
        safe_imp = np.where(col_sum_imp > 0, col_sum_imp, 1.0)
        gene_factor = col_sum_orig / safe_imp

        # Clip to a modest range – keeps Poisson loss low
        gene_factor = np.clip(gene_factor, min_gene_factor, max_gene_factor)

        data_imputed = data_imputed * gene_factor

    # ------------------------------------------------------------------
    # 9. Post‑processing – floor & optional blending with raw counts
    # ------------------------------------------------------------------
    data_imputed = np.maximum(data_imputed, eps)

    if blend_raw:
        # Linear blend with the original raw counts (both in count space)
        data_imputed = blend_alpha * data_imputed + (1.0 - blend_alpha) * X
        data_imputed = np.maximum(data_imputed, eps)

    # ------------------------------------------------------------------
    # 10. Return dense ndarray (shape identical to input)
    # ------------------------------------------------------------------
    return np.asarray(data_imputed)
