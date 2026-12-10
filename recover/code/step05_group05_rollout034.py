# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
#  • Anscombe VST (sqrt(x + 3/8))
#  • Gene‑wise robust scaling before diffusion
#  • Graph built on log‑CPM HVGs (reverse‑norm trick)
#  • L2‑row normalisation in √‑space + exact inverse Anscombe
#  • Linear blend of raw and diffused signal (α‑mix)
#  • Mild shrinkage of tiny positive entries
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics
from scipy.stats import median_absolute_deviation


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe VST: sqrt(X + 3/8)."""
    return np.sqrt(X + 3.0 / 8.0)


def _unanscombe_transform(Y: np.ndarray) -> np.ndarray:
    """Inverse Anscombe (Y**2 - 3/8) with non‑negative clipping."""
    out = Y * Y - 3.0 / 8.0
    np.maximum(out, 0, out=out)
    return out


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress tiny positive entries: x → x²/(x+β)  (zero stays zero)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _select_hvg_log_counts(X: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """Very cheap HVG selection on log‑CPM (proxy for Scanpy’s HVG)."""
    lib = X.sum(axis=1, keepdims=True)
    lib[lib == 0] = 1.0
    norm = X / lib * 1e4
    log_norm = np.log1p(norm)
    var = np.var(log_norm, axis=0, ddof=1)
    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])
    idx = np.argpartition(var, -n_top)[-n_top:]
    return idx


def _robust_gene_std(X: np.ndarray) -> np.ndarray:
    """Robust estimate of per‑gene standard deviation (MAD × 1.4826)."""
    # X is assumed non‑negative, dense float64
    med = np.median(X, axis=0)
    mad = median_absolute_deviation(X, axis=0, scale='normal')
    # Convert MAD to an estimate of the standard deviation
    std = mad * 1.4826
    # Fall back to classical std where MAD==0
    zero_mask = std == 0
    if np.any(zero_mask):
        std[zero_mask] = np.std(X[:, zero_mask], axis=0, ddof=1)
        std[zero_mask] = np.where(std[zero_mask] == 0, 1.0, std[zero_mask])
    return std


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Apply the row‑stochastic diffusion operator n_iter times."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.03,
    alpha: float = 0.85,
    n_hvg: int = 3000,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion that

    1. Applies the Anscombe VST (sqrt(x + 3/8)).
    2. Builds the neighbour graph on log‑CPM highly‑variable genes
       (the *reverse‑normalisation* trick).
    3. Scales each gene by a robust per‑gene standard deviation.
    4. Diffuses the scaled √‑counts, then linearly blends raw & diffused signal.
    5. Undoes the gene scaling, performs **L2‑normalisation** in √‑space,
       squares, removes the Anscombe offset and rescales to the original
       library size.
    6. Optionally compresses extremely small positive predictions.

    The function returns a dense ``np.ndarray`` of the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling – dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Anscombe VST on raw counts
    # ------------------------------------------------------------------
    X_sqrt = _anscombe_transform(X_arr)          # (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  HVG selection on log‑CPM (graph construction only)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg = min(int(n_hvg), n_genes)
    hvg_idx = _select_hvg_log_counts(X_arr, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] Using {len(hvg_idx)} HVGs for graph construction")

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on log‑CPM HVGs (reverse‑norm trick)
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    norm = X_arr / libsize * 1e4
    log_norm = np.log1p(norm)
    graph_input = log_norm[:, hvg_idx]           # (cells, n_hvg)

    graph = graphtools.Graph(
        graph_input,
        n_pca=n_pca if graph_input.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op      # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 4️⃣  Robust gene‑wise scaling (divide by robust std)
    # ------------------------------------------------------------------
    gene_std = _robust_gene_std(X_sqrt)          # (genes,)
    # Guard against any remaining zeros
    gene_std[gene_std == 0] = 1.0
    X_scaled = X_sqrt / gene_std                 # (cells, genes)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the scaled √‑data
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nystrom approximation – use the low‑rank representation stored in the graph.
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_scaled = graph.inverse_transform(data_to_diffuse, columns=None)
        # Convert back to original gene space and undo scaling
        diffused_scaled = diffused_scaled / gene_std
    else:
        diffused_scaled = _diffuse_data(X_scaled, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused scaled √‑values
    # ------------------------------------------------------------------
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))    # clip to [0,1]
    blended_scaled = (1.0 - alpha) * X_scaled + alpha * diffused_scaled

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling (back to √‑space)
    # ------------------------------------------------------------------
    blended_sqrt = blended_scaled * gene_std    # still √‑space

    # ------------------------------------------------------------------
    # 8️⃣  Row‑wise **L2** normalisation in √‑space (reverse‑norm trick)
    # ------------------------------------------------------------------
    # L2 norm per cell
    row_norm = np.linalg.norm(blended_sqrt, axis=1, keepdims=True)   # (cells,1)
    # Avoid division by zero (all‑zero cell)
    row_norm[row_norm == 0] = 1.0
    blended_norm = blended_sqrt / row_norm   # each cell now has unit L2 norm

    # ------------------------------------------------------------------
    # 9️⃣  Inverse Anscombe → approximate counts (still scaled)
    # ------------------------------------------------------------------
    # (sqrt → count) before any library‑size correction
    base_counts = _unanscombe_transform(blended_norm)   # (cells, genes)

    # ------------------------------------------------------------------
    # 🔟  Rescale to original library size (preserve total UMI count per cell)
    # ------------------------------------------------------------------
    libsize_vec = X_arr.sum(axis=1)                     # (cells,)
    # Sum of the (offset–corrected) predictions per cell
    row_sums = base_counts.sum(axis=1, keepdims=True)   # (cells,1)
    # Guard against pathological zero rows
    row_sums[row_sums == 0] = 1.0
    scaling_factor = libsize_vec[:, None] / row_sums   # (cells,1)
    denoised = base_counts * scaling_factor

    # Numerical safety – enforce non‑negativity.
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional shrinkage of tiny positive values (helps Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔚  Return the denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
