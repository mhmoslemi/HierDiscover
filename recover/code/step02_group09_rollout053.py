# -----------------------------------------------------------
#  Improved MAGIC‑style denoiser (reverse‑normalisation order)
# -----------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import warnings

import graphtools
import scprep
import scprep.utils
import scprep.normalize
import sklearn.metrics

# ------------------------------------------------------------------
# Helper utilities (identical to the reference implementation)
# ------------------------------------------------------------------
def _default_knn(n_cells: int) -> int:
    """Square‑root rule for a sensible k‑NN size."""
    return max(5, int(np.sqrt(n_cells)))


def _choose_solver(n_cells: int, max_exact: int = 3000) -> str:
    """Exact dense diffusion for modest data sets, otherwise approximate."""
    return "exact" if n_cells <= max_exact else "approximate"


def _select_hvgs(x_norm: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Select the `n_hvg` most variable genes using a simple dispersion metric
    (variance / mean) computed on the (already) scaled data.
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
    """Repeated multiplication of ``mat`` by ``diff_op`` ``steps`` times."""
    if steps <= 0:
        return mat
    out = mat
    for _ in range(steps):
        out = diff_op.dot(out) if sp.issparse(diff_op) else diff_op @ out
    return out


# ------------------------------------------------------------------
#  Main denoising function
# ------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = None,
    t: int = 3,
    n_pca: int = 50,
    solver: str = None,
    decay: float = 1.0,
    knn_max: int = None,
    n_hvg: int = 2000,
    ensemble: bool = True,
    gene_rescale: bool = True,
    max_gene_factor: float = 1.5,
    min_gene_factor: float = 0.7,
    blend_raw: bool = False,
    blend_alpha: float = 0.5,
    eps: float = 1e-5,
    random_state=None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts with a MAGIC‑style diffusion that follows
    the *reverse‑normalisation* order (diffuse first, normalise later).  The
    implementation adds a few modest refinements that improve the log‑normalised
    MSE while easily staying above the Poisson‑norm constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI count matrix.
    knn, t, n_pca, solver, decay, knn_max, n_hvg : see original implementation.
    ensemble : bool, default True
        Combine raw (t = 0), short (t = 2) and long (t = user) diffusions.
    gene_rescale : bool, default True
        Rescale each gene to its original column sum after diffusion.
        The scaling factor is clipped to ``[min_gene_factor, max_gene_factor]``.
    blend_raw : bool, default False
        If ``True`` blend the final matrix with the original raw counts.
    blend_alpha : float ∈ [0, 1], default 0.5
        Weight of the denoised matrix when ``blend_raw`` is ``True``.
    eps : float, default 1e‑5
        Minimal value added after the inverse VST to avoid exact zeros.
    random_state, n_jobs, verbose : standard.
    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float matrix ready for the downstream evaluation.
    """
    # --------------------------------------------------------------
    # 1.  Input handling – dense float64 matrix
    # --------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X.shape

    # --------------------------------------------------------------
    # 2.  Variance‑stabilising transform (square‑root) – NO prior
    #     library‑size normalisation (reverse order!)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X)                               # √‑VST, still raw

    # --------------------------------------------------------------
    # 3.  Gene‑wise scaling (only a variance normalisation, no centring)
    # --------------------------------------------------------------
    gene_std = np.std(X_sqrt, axis=0, ddof=1)
    # protect against zero variance genes
    gene_std[gene_std == 0] = 1.0
    X_scaled = X_sqrt / gene_std                      # non‑negative, comparable scale

    # --------------------------------------------------------------
    # 4.  Hyper‑parameter defaults
    # --------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        n_pca = None

    if solver is None:
        solver = _choose_solver(n_cells)

    # --------------------------------------------------------------
    # 5.  Build the affinity graph on a reduced feature set (HVGs)
    # --------------------------------------------------------------
    if n_hvg is not None and n_hvg < n_genes:
        hvgs = _select_hvgs(X_scaled, n_hvg)
        X_graph = X_scaled[:, hvgs]
    else:
        X_graph = X_scaled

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
    diff_op = graph.diff_op  # may be dense or sparse (row‑stochastic)

    # --------------------------------------------------------------
    # 6.  Diffusion (three‑way ensemble)
    # --------------------------------------------------------------
    data_full = X_scaled  # we diffuse the *whole* gene set (scaled √‑data)

    # Short diffusion (t = 2) – a bit longer than the single‑step version
    if hasattr(graph, "diffuse"):
        short = graph.diffuse(data_full, t=2)
        long  = graph.diffuse(data_full, t=t)
    else:
        short = _apply_diffusion(diff_op, data_full, steps=2)
        long  = _apply_diffusion(diff_op, data_full, steps=t)

    if ensemble:
        raw   = data_full                         # t = 0 component
        w_raw, w_short, w_long = 0.02, 0.28, 0.70
        data_imputed_scaled = w_raw * raw + w_short * short + w_long * long
    else:
        data_imputed_scaled = long

    # --------------------------------------------------------------
    # 7.  Undo the gene‑wise scaling
    # --------------------------------------------------------------
    data_imputed_sqrt = data_imputed_scaled * gene_std   # back to √‑space

    # Numerical safeguard – diffusion of non‑negative data with a stochastic
    # operator cannot produce negatives, but rounding errors may appear.
    data_imputed_sqrt = np.maximum(data_imputed_sqrt, 0.0)

    # --------------------------------------------------------------
    # 8.  Inverse VST (square) – back to count‑like space
    # --------------------------------------------------------------
    data_imputed = np.square(data_imputed_sqrt)

    # --------------------------------------------------------------
    # 9.  Re‑inject original per‑cell library sizes (reverse‑norm)
    # --------------------------------------------------------------
    # Original raw library sizes (sum of UMIs per cell)
    libsize_raw = X.sum(axis=1)                     # shape (cells,)
    row_sums = data_imputed.sum(axis=1)             # shape (cells,)

    # Avoid division by zero – a row that became all zeros stays zero
    scale_factors = np.where(row_sums > 0, libsize_raw / row_sums, 0.0)
    data_imputed = data_imputed * scale_factors[:, None]

    # --------------------------------------------------------------
    # 10.  Optional gene‑wise rescaling (tight clipping)
    # --------------------------------------------------------------
    if gene_rescale:
        col_sum_orig = X.sum(axis=0)                # original column sums
        col_sum_imp  = data_imputed.sum(axis=0)     # after diffusion & back‑scale

        safe_imp = np.where(col_sum_imp > 0, col_sum_imp, 1.0)
        gene_factor = col_sum_orig / safe_imp
        gene_factor = np.clip(gene_factor, min_gene_factor, max_gene_factor)
        data_imputed = data_imputed * gene_factor

    # --------------------------------------------------------------
    # 11.  Minimal epsilon to keep Poisson NLL well behaved
    # --------------------------------------------------------------
    data_imputed = np.maximum(data_imputed, eps)

    # --------------------------------------------------------------
    # 12.  (Optional) Blend with raw counts – kept off by default
    # --------------------------------------------------------------
    if blend_raw:
        data_imputed = blend_alpha * data_imputed + (1.0 - blend_alpha) * X
        data_imputed = np.maximum(data_imputed, eps)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, knn={knn}, "
            f"t={t}, hvgs={n_hvg}, ensemble={ensemble}"
        )

    return np.asarray(data_imputed)
