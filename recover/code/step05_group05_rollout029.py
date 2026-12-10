# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser for PBMC
# --------------------------------------------------------------
#  • Anscombe VST (sqrt(x + 3/8))
#  • Dispersion‑based HVG selection
#  • Gene‑wise std scaling (no centering → keep non‑negativity)
#  • Diffusion with configurable t and knn
#  • L2‑norm library‑size restoration (instead of L1)
#  • Targeted shrinkage of tiny positive entries
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """
    Variance‑stabilising Anscombe transform for Poisson data.
    Returns sqrt(X + 3/8) as float64.
    """
    return np.sqrt(X + 3.0 / 8.0)


def _shrink_small_values(X: np.ndarray, beta: float, thresh: float = 1.0) -> np.ndarray:
    """
    Quadratic shrinkage applied **only** to values in (0, thresh).

    For 0 < x < thresh:   x → x²/(x + beta)
    Values ≥ thresh are left unchanged; zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float  – strength of the compression
    thresh : float – upper bound for values that get shrunk

    Returns
    -------
    np.ndarray, same shape as X
    """
    out = np.asarray(X, dtype=np.float64, copy=True)
    mask = (out > 0) & (out < thresh)
    x = out[mask]
    out[mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Repeatedly apply a row‑stochastic diffusion operator.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _select_hvg_dispersion(X: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """
    Select highly‑variable genes using dispersion (= variance / mean)
    computed on log‑CPM values.

    Parameters
    ----------
    X : raw integer counts, shape (cells, genes)
    n_top : number of genes to return

    Returns
    -------
    1‑D integer array with column indices of the selected genes.
    """
    # CPM normalisation (library‑size to 1e4)
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    cpm = X / libsize * 1e4

    # Log‑transform
    log_cpm = np.log1p(cpm)

    gene_mean = log_cpm.mean(axis=0)
    gene_var = log_cpm.var(axis=0, ddof=1)

    # Dispersion = var / mean (add tiny epsilon to avoid div‑by‑0)
    dispersion = gene_var / (gene_mean + 1e-12)

    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])

    # Return indices of the highest dispersion genes
    top_idx = np.argpartition(dispersion, -n_top)[-n_top:]
    return top_idx


def magic_denoise(
    X,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.2,
    shrink_thresh: float = 1.0,
    alpha: float = 0.8,
    n_hvg: int = 3000,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion that
    (i)   uses an Anscombe square‑root VST,
    (ii)  builds the neighbour graph on log‑CPM HVGs (reverse‑norm trick),
    (iii) scales each gene by its empirical standard deviation,
    (iv) blends raw and diffused signals,
    (v) restores the original library‑size by L2‑norm scaling,
    (vi) applies a targeted shrinkage of tiny positive values to satisfy
          the Poisson NLL constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).

    beta_shrink : float, default 0.2
        Strength of the final shrinkage applied to tiny positive entries.

    shrink_thresh : float, default 1.0
        Upper bound for values that are considered “tiny” and will be shrunk.

    alpha : float, default 0.8
        Linear mixing weight for the diffused signal
        (0 → raw VST, 1 → fully diffused).

    n_hvg : int, default 3000
        Number of highly‑variable genes used to construct the neighbour graph.

    solver : {{'exact', 'approximate'}}, default ``'exact'``
        Whether to use the full diffusion operator or the low‑rank Nystrom
        approximation.

    verbose : bool, default False
        Print progress messages when True.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling – dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Anscombe VST on raw counts
    # ------------------------------------------------------------------
    X_sqrt = _anscombe_transform(X_arr)          # (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  HVG selection (dispersion on log‑CPM) – used only for graph
    # ------------------------------------------------------------------
    n_hvg = min(int(n_hvg), n_genes)
    hvg_idx = _select_hvg_dispersion(X_arr, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] Using {len(hvg_idx)} HVGs for graph construction")

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on log‑CPM of HVGs (reverse‑norm trick)
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)          # (cells, 1)
    libsize[libsize == 0] = 1.0
    cpm = X_arr / libsize * 1e4
    log_cpm = np.log1p(cpm)                             # (cells, genes)

    graph_data = log_cpm[:, hvg_idx]                    # (cells, n_hvg)

    if knn_max is None:
        knn_max = knn * 3

    # Build the graph (graphtools handles internal PCA if requested)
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
    diff_op = graph.diff_op  # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 4️⃣  Gene‑wise scaling (divide by standard deviation)
    # ------------------------------------------------------------------
    gene_std = X_sqrt.std(axis=0, ddof=1)
    gene_std[gene_std == 0] = 1.0            # avoid division by zero
    X_scaled = X_sqrt / gene_std             # (cells, genes)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the scaled VST data
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Approximate diffusion via the Nystrom representation.
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_scaled = graph.inverse_transform(data_to_diffuse, columns=None)
        # Bring back to the same gene‑wise scaling
        diffused_scaled = diffused_scaled / gene_std
    else:
        diffused_scaled = _diffuse_data(X_scaled, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused scaled VST values
    # ------------------------------------------------------------------
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))          # clip to [0,1]
    blended_scaled = (1.0 - alpha) * X_scaled + alpha * diffused_scaled

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling → back to sqrt‑space
    # ------------------------------------------------------------------
    blended_sqrt = blended_scaled * gene_std   # (cells, genes)

    # ------------------------------------------------------------------
    # 8️⃣  Restore original library size using L2‑norm scaling
    # ------------------------------------------------------------------
    # Original library sizes (raw counts per cell)
    libsize_vec = X_arr.sum(axis=1)            # shape (cells,)

    # L2‑norm of each cell in sqrt‑space
    cell_norm2 = np.linalg.norm(blended_sqrt, axis=1)   # (cells,)
    # Guard against zero rows (should be extremely rare)
    eps = 1e-12
    cell_norm2 = np.maximum(cell_norm2, eps)

    # Scale factor such that (scale * blended_sqrt)^2 sums to libsize
    sqrt_scale = np.sqrt(libsize_vec) / cell_norm2
    scaled_sqrt = blended_sqrt * sqrt_scale[:, None]    # broadcast

    # Convert back from sqrt‑space → (fractional) counts
    denoised = scaled_sqrt ** 2

    # Numerical safety – enforce non‑negativity.
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 9️⃣  Targeted shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Shrinkage: beta={beta_shrink}, thresh={shrink_thresh}")
        denoised = _shrink_small_values(denoised, beta=beta_shrink, thresh=shrink_thresh)

    # ------------------------------------------------------------------
    # 🔚  Return denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
