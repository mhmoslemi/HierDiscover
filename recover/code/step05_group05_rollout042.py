# --------------------------------------------------------------
#  Enhanced reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
#  • Anscombe VST (sqrt(x + 3/8)) with exact inverse
#  • Gene‑wise scaling before diffusion
#  • Dispersion‑based HVG selection on log‑CPM
#  • Linear blend of raw & diffused signal (α)
#  • Precise per‑cell library‑size rescaling after inverse VST
#  • Final tiny‑value shrinkage (β) for Poisson NLL
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics

# ----------------------------------------------------------------------
#  Helper functions (all top‑level – no closures)
# ----------------------------------------------------------------------


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data."""
    return np.sqrt(X + 3.0 / 8.0)


def _anscombe_inverse(Y: np.ndarray) -> np.ndarray:
    """Exact inverse of Anscombe transform: Y² – 3/8 (clipped at 0)."""
    out = Y * Y - 3.0 / 8.0
    np.maximum(out, 0, out=out)
    return out


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress tiny positive entries while leaving larger ones unchanged.

    For each x > 0 the map  x → x²/(x+β) is applied; zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Repeatedly apply a row‑stochastic diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _select_hvg_dispersion(X: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """
    Select highly‑variable genes using dispersion of log‑CPM.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    n_top : int
        Number of genes to return.

    Returns
    -------
    np.ndarray
        1‑D array with the column indices of the selected genes.
    """
    # CPM log‑normalisation (same as the graph‑building step)
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    norm = X / libsize * 1e4
    log_norm = np.log1p(norm)

    gene_mean = np.mean(log_norm, axis=0)
    gene_var = np.var(log_norm, axis=0, ddof=1)
    # Prevent division‑by‑zero for genes with mean≈0
    dispersion = gene_var / (gene_mean + 1e-12)

    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])
    top_idx = np.argpartition(dispersion, -n_top)[-n_top:]
    return top_idx


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.05,
    alpha: float = 0.60,
    n_hvg: int = 2000,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion that:
    (i)   uses the Anscombe VST,
    (ii)  builds the neighbour graph on *log‑CPM* HVGs (reverse‑norm trick),
    (iii) scales each gene by its empirical std before diffusion,
    (iv) linearly blends raw and diffused signals,
    (v) applies the exact inverse VST and rescales to the original library size,
    (vi) finally compresses tiny positive values to satisfy the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).
    beta_shrink : float, default 0.05
        Strength of the final shrinkage applied to tiny positive entries.
    alpha : float, default 0.60
        Mixing weight for the diffused signal (0 → raw VST,
        1 → fully diffused).
    n_hvg : int, default 2000
        Number of highly‑variable genes used to construct the neighbour graph.
    solver : {{'exact', 'approximate'}}, default ``'exact'``
        Whether to use the full diffusion operator or the low‑rank Nystrom.
    verbose : bool, default False
        Print progress messages when True.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and can be
        interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling – dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Library sizes (per‑cell total counts)
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1)       # shape (n_cells,)
    if verbose:
        print("[magic_denoise] Mean library size :", libsize.mean())

    # ------------------------------------------------------------------
    # 2️⃣  Anscombe VST on raw counts
    # ------------------------------------------------------------------
    X_sqrt = _anscombe_transform(X_arr)   # (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection on log‑CPM (graph building only)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg = min(int(n_hvg), n_genes)
    hvg_idx = _select_hvg_dispersion(X_arr, n_top=n_hvg)
    if verbose:
        print(f"[magic_denoise] Using {len(hvg_idx)} HVGs for graph construction")

    # ------------------------------------------------------------------
    # 4️⃣  Build neighbour graph on log‑CPM HVGs (reverse‑norm trick)
    # ------------------------------------------------------------------
    libsize_cell = X_arr.sum(axis=1, keepdims=True)
    libsize_cell[libsize_cell == 0] = 1
    cpm = X_arr / libsize_cell * 1e4
    log_cpm = np.log1p(cpm)
    graph_data = log_cpm[:, hvg_idx]   # (cells, n_hvg)

    graph = graphtools.Graph(
        graph_data,
        n_pca=n_pca if graph_data.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op    # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 5️⃣  Gene‑wise scaling (divide by standard deviation)
    # ------------------------------------------------------------------
    gene_std = X_sqrt.std(axis=0, ddof=1)
    # Guard against zero‑std (all‑zero genes)
    gene_std[gene_std == 0] = 1.0
    X_scaled = X_sqrt / gene_std   # still non‑negative

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the scaled VST data
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Approximate diffusion via the Nystrom representation.
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_scaled = graph.inverse_transform(data_to_diffuse, columns=None)
        # Convert back to the original gene space and undo the std‑scaling.
        diffused_scaled = diffused_scaled / gene_std
    else:
        diffused_scaled = _diffuse_data(X_scaled, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Linear blend of raw and diffused scaled VST values
    # ------------------------------------------------------------------
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))    # clip to [0,1]
    blended_scaled = (1.0 - alpha) * X_scaled + alpha * diffused_scaled

    # ------------------------------------------------------------------
    # 8️⃣  Undo gene‑wise scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    blended_sqrt = blended_scaled * gene_std   # (cells, genes)

    # ------------------------------------------------------------------
    # 9️⃣  Exact inverse Anscombe transform + per‑cell library‑size rescaling
    # ------------------------------------------------------------------
    # 9a – square (still in sqrt‑space)
    squared = blended_sqrt ** 2

    # 9b – remove the Anscombe constant
    pred_counts = squared - 3.0 / 8.0
    np.maximum(pred_counts, 0, out=pred_counts)   # enforce non‑negativity

    # 9c – per‑cell scaling so that each cell’s total equals its original libsize
    total_pred = pred_counts.sum(axis=1, keepdims=True)
    # Avoid division by zero (unlikely but safe)
    total_pred[total_pred == 0] = 1.0
    scaling = libsize[:, None] / total_pred   # shape (cells,1)
    denoised = pred_counts * scaling

    # ------------------------------------------------------------------
    # 🔟  Optional shrinkage of tiny positive values (crucial for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🧹  Final safety – enforce non‑negativity and dtype
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised = denoised.astype(np.float64, copy=False)

    if verbose:
        print("[magic_denoise] Finished – output shape :", denoised.shape)

    return denoised
