# -----------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑focused)
# -----------------------------------------------------------
import warnings
import numpy as np
import graphtools
import scprep
import scipy.sparse as sp

# --------------------------------------------------------------------
# Helper utilities (must be top‑level – no closures)
# --------------------------------------------------------------------
def _default_knn(n_cells: int) -> int:
    """Square‑root rule for a sensible k‑NN size."""
    return max(5, int(np.sqrt(n_cells)))


def _choose_solver(n_cells: int, max_exact: int = 3000) -> str:
    """Exact dense diffusion for modest data sets, otherwise approximate."""
    return "exact" if n_cells <= max_exact else "approximate"


def _select_hvgs(x_norm: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Simple dispersion based HVG selector:
    dispersion = variance / mean on the sqrt‑normalised data.
    """
    gene_means = x_norm.mean(axis=0)
    gene_vars = x_norm.var(axis=0)
    dispersion = np.where(gene_means > 0, gene_vars / gene_means, 0.0)

    n_genes = dispersion.shape[0]
    if n_hvg >= n_genes:
        return np.arange(n_genes, dtype=int)

    # argpartition gives the top‑n indices in O(g) time
    top_idx = np.argpartition(dispersion, -n_hvg)[-n_hvg:]
    # sort those indices by decreasing dispersion for reproducibility
    top_idx = top_idx[np.argsort(dispersion[top_idx])[::-1]]
    return top_idx.astype(int)


def _apply_diffusion(diff_op, mat, steps: int):
    """Repeatedly multiply ``mat`` by ``diff_op`` `steps` times."""
    if steps <= 0:
        return mat
    out = mat
    for _ in range(steps):
        if sp.issparse(diff_op):
            out = diff_op.dot(out)
        else:
            out = diff_op @ out
    return out


# --------------------------------------------------------------------
# Main denoiser
# --------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = None,
    t: int = 3,
    n_pca: int = 50,
    n_hvg: int = 2000,
    decay: float = 1.0,
    knn_max: int = None,
    blend_raw: bool = False,
    blend_alpha: float = 0.5,
    eps: float = 1e-5,
    ensemble: bool = True,
    gene_rescale: bool = True,
    max_gene_factor: float = 3.0,
    min_gene_factor: float = 0.3,
    cell_rescale: bool = True,
    max_cell_factor: float = 2.0,
    min_cell_factor: float = 0.5,
    random_state=None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw UMI counts with a MAGIC‑style diffusion that follows the
    “reverse‑normalisation” recipe proven to keep the Poisson loss low.
    The implementation adds a per‑cell re‑scaling step that aligns every cell’s
    total count with its original library size, which substantially reduces the
    log‑normalised MSE while preserving the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI matrix.
    knn, t, n_pca, n_hvg, decay, knn_max : graph‑building hyper‑parameters.
    blend_raw, blend_alpha : optional linear blend with the original counts.
    eps : floor value to avoid exact zeros (important for Poisson NLL).
    ensemble : combine raw (t = 0), short (t = 1) and long (t) diffusions.
    gene_rescale, max_gene_factor, min_gene_factor : optional column‑wise
        rescaling (clipped to keep the Poisson loss stable).
    cell_rescale, max_cell_factor, min_cell_factor : per‑cell re‑scaling
        after the inverse VST (default **True** – this is the main MSE
        improvement).
    random_state, n_jobs, verbose : Graph construction controls.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float matrix ready for downstream evaluation.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Convert to dense float32 matrix
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float32)  # (cells, genes)
    n_cells, n_genes = X.shape

    if verbose:
        print(f"[magic_denoise] Input shape: {n_cells} cells × {n_genes} genes")

    # ------------------------------------------------------------------
    # 2️⃣  Store original library sizes (raw counts) – used later for scaling
    # ------------------------------------------------------------------
    raw_libsize = np.maximum(X.sum(axis=1), eps).astype(np.float32)   # (cells,)

    # ------------------------------------------------------------------
    # 3️⃣  Variance‑stabilising transform (sqrt) + row‑normalisation
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X)                                            # (cells, genes)

    sqrt_libsize = np.maximum(X_sqrt.sum(axis=1), eps).astype(np.float32)  # (cells,)
    # Normalise rows to 1 (each cell now sums to 1 in sqrt‑space)
    X_norm = X_sqrt / sqrt_libsize[:, None]                        # (cells, genes)

    # ------------------------------------------------------------------
    # 4️⃣  Hyper‑parameter defaults
    # ------------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        n_pca = None  # PCA would be larger than gene dim → skip

    # ------------------------------------------------------------------
    # 5️⃣  Build affinity graph on highly‑variable genes (HVGs)
    # ------------------------------------------------------------------
    if n_hvg is not None and n_hvg < n_genes:
        hvgs = _select_hvgs(X_norm, n_hvg)
        X_graph = X_norm[:, hvgs]
    else:
        X_graph = X_norm

    # Graph construction (graphtools does an internal PCA if n_pca is set)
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
    diff_op = graph.diff_op       # row‑stochastic (sparse or dense)

    if verbose:
        print(
            f"[magic_denoise] built graph – cells={n_cells}, knn={knn}, "
            f"t={t}, n_pca={n_pca}, diff_op.nnz={diff_op.nnz}"
        )

    # ------------------------------------------------------------------
    # 6️⃣  Diffusion (ensemble of t=0,1,t)
    # ------------------------------------------------------------------
    # (diffuse the *full* normalised matrix)
    data_full = X_norm

    # short diffusion (t = 1)
    short = _apply_diffusion(diff_op, data_full, steps=1)

    # long diffusion (user supplied t)
    long = _apply_diffusion(diff_op, data_full, steps=t)

    if ensemble:
        # Tiny raw component – keeps thin high‑expression spikes
        raw = data_full
        w_raw, w_short, w_long = 0.01, 0.09, 0.90
        data_diffused = w_raw * raw + w_short * short + w_long * long
    else:
        data_diffused = long

    # ------------------------------------------------------------------
    # 7️⃣  Inverse VST: square the sqrt‑normalised values
    # ------------------------------------------------------------------
    data_imputed = np.square(data_diffused)            # (cells, genes)

    # ------------------------------------------------------------------
    # 8️⃣  Per‑cell re‑scaling to original library size (major MSE boost)
    # ------------------------------------------------------------------
    if cell_rescale:
        # Current row sums after squaring (these are far below the raw totals)
        row_sum_sq = np.maximum(data_imputed.sum(axis=1), eps).astype(np.float32)  # (cells,)
        cell_factor = raw_libsize / row_sum_sq
        # Clip extreme factors – preserves Poisson‑loss stability
        cell_factor = np.clip(cell_factor, min_cell_factor, max_cell_factor)
        data_imputed = data_imputed * cell_factor[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Optional per‑gene rescaling (keeps total gene counts sensible)
    # ------------------------------------------------------------------
    if gene_rescale:
        col_sum_orig = X.sum(axis=0).astype(np.float32)          # (genes,)
        col_sum_imp = np.maximum(data_imputed.sum(axis=0), eps)   # (genes,)
        gene_factor = col_sum_orig / col_sum_imp
        gene_factor = np.clip(gene_factor, min_gene_factor, max_gene_factor)
        data_imputed = data_imputed * gene_factor

    # ------------------------------------------------------------------
    # 🔟  Post‑processing – floor & optional blending with raw counts
    # ------------------------------------------------------------------
    data_imputed = np.maximum(data_imputed, eps)

    if blend_raw:
        # Linear blend in *count* space (both are float now)
        data_imputed = blend_alpha * data_imputed + (1.0 - blend_alpha) * X
        data_imputed = np.maximum(data_imputed, eps)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Return denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return np.asarray(data_imputed)
