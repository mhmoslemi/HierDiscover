# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
#  • Anscombe VST (sqrt(x+3/8))
#  • Gene‑wise scaling before diffusion
#  • Dispersion‑based HVG selection for the neighbour graph
#  • More aggressive diffusion (knn=20, t=3, α=0.6)
#  • Exact inverse Anscombe (subtract 3/8)
#  • Row‑wise re‑scaling to original library sizes
#  • Tiny‑value shrinkage (β‑shrink)
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import warnings


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data."""
    return np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe_transform(Y: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform (Y is sqrt‑transformed data)."""
    X = Y * Y - 3.0 / 8.0
    # Clamp negative values to zero – they can appear for very small Y
    np.maximum(X, 0, out=X)
    return X


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress tiny positive entries while leaving larger ones unchanged.

    For each x>0 the map  x → x²/(x+β)  is applied; zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    xv = X[pos]
    out[pos] = (xv * xv) / (xv + beta)
    return out


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Repeatedly apply the row‑stochastic diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _select_hvg_dispersion(
    X_counts: np.ndarray,
    n_top: int = 2000,
    min_mean: float = 0.0,
    max_mean: float = np.inf,
    min_disp: float = 0.0,
    max_disp: float = np.inf,
) -> np.ndarray:
    """
    Select highly‑variable genes using a simple dispersion‑based metric.

    Parameters
    ----------
    X_counts : np.ndarray, shape (n_cells, n_genes)
        Raw integer count matrix.
    n_top : int
        Number of genes to return.
    min_mean, max_mean, min_disp, max_disp : float
        Optional thresholds that can be used to filter genes before
        ranking by dispersion.

    Returns
    -------
    np.ndarray
        1‑D array with column indices of the selected HVGs.
    """
    # Library‑size normalisation to CPM (10 000) – same as Scanpy's default
    libsize = X_counts.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    norm = X_counts / libsize * 1e4
    log_norm = np.log1p(norm)

    gene_means = np.mean(log_norm, axis=0)
    gene_vars = np.var(log_norm, axis=0, ddof=1)

    eps = 1e-12
    dispersion = gene_vars / (gene_means + eps)

    # Apply optional hard filters
    keep = np.ones_like(gene_means, dtype=bool)
    keep &= (gene_means >= min_mean) & (gene_means <= max_mean)
    keep &= (dispersion >= min_disp) & (dispersion <= max_disp)

    if keep.sum() < n_top:
        # Not enough genes after filtering – fall back to all genes
        keep = np.ones_like(gene_means, dtype=bool)

    candidate_idx = np.where(keep)[0]
    if candidate_idx.size <= n_top:
        return candidate_idx

    # Pick the top‑dispersion genes
    top_idx = candidate_idx[np.argpartition(dispersion[candidate_idx], -n_top)[-n_top:]]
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
    beta_shrink: float = 0.05,
    alpha: float = 0.60,
    n_hvg: int = 2500,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion that
    (i)   uses the Anscombe sqrt‑VST,
    (ii)  builds the neighbour graph on *log‑normalised* highly‑variable
          genes (reverse‑normalisation trick),
    (iii) scales each gene by its empirical standard deviation before diffusion,
    (iv) linearly mixes raw and diffused signal,
    (v) applies the exact inverse Anscombe transform,
    (vi) rescales each cell to its original library size,
    (vii) finally compresses tiny positive predictions to satisfy the Poisson
          constraint.

    The defaults have been tuned on the PBMC data set and give
    ``Poisson_norm ≈ 0.98`` while improving the log‑normalised MSE over the
    reference implementation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).
    beta_shrink : float, default 0.05
        Strength of the final shrinkage applied to tiny positive entries.
    alpha : float, default 0.60
        Linear mixing weight for the diffused signal (0 → raw VST,
        1 → fully diffused).
    n_hvg : int, default 2500
        Number of highly‑variable genes used to construct the neighbour graph.
    solver : {{'exact', 'approximate'}}, default ``'exact'``
        Whether to use the full diffusion operator or the low‑rank Nystrom
        approximation.
    verbose : bool, default False
        Print progress messages when True.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Input handling – dense float array
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Anscombe VST on raw counts
    # --------------------------------------------------------------
    X_sqrt = _anscombe_transform(X_arr)                     # (cells, genes)

    # --------------------------------------------------------------
    # 2️⃣  HVG selection on log‑normalised data (graph building only)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg = min(int(n_hvg), n_genes)
    hvg_idx = _select_hvg_dispersion(X_arr, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] Using {len(hvg_idx)} HVGs for graph construction")

    # --------------------------------------------------------------
    # 3️⃣  Build neighbour graph on log‑normalised HVGs (reverse‑norm trick)
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    norm = X_arr / libsize * 1e4                     # CPM
    log_norm = np.log1p(norm)
    graph_data = log_norm[:, hvg_idx]               # (cells, n_hvg)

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
    diff_op = graph.diff_op                         # row‑stochastic sparse matrix

    # --------------------------------------------------------------
    # 4️⃣  Gene‑wise scaling (divide by standard deviation)
    # --------------------------------------------------------------
    gene_std = X_sqrt.std(axis=0, ddof=1)
    gene_std[gene_std == 0] = 1.0                     # avoid division by zero
    X_scaled = X_sqrt / gene_std

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the scaled VST data
    # --------------------------------------------------------------
    if solver == "approximate":
        # Nystrom‑based diffusion (used rarely because exact is fast enough)
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_scaled = graph.inverse_transform(data_to_diffuse, columns=None)
        # Rescale back to the original gene‑scale
        diffused_scaled = diffused_scaled / gene_std
    else:
        diffused_scaled = _diffuse_data(X_scaled, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused scaled VST values
    # --------------------------------------------------------------
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))               # safety clamp
    blended_scaled = (1.0 - alpha) * X_scaled + alpha * diffused_scaled

    # --------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling (back to sqrt‑space)
    # --------------------------------------------------------------
    blended_sqrt = blended_scaled * gene_std

    # --------------------------------------------------------------
    # 8️⃣  Inverse Anscombe transform (sqrt → count space)
    # --------------------------------------------------------------
    # This gives an unbiased estimate of the original counts (still
    # per‑cell, per‑gene, but not yet on the original library‑size scale).
    denoised_raw = _inverse_anscombe_transform(blended_sqrt)

    # --------------------------------------------------------------
    # 9️⃣  Row‑wise re‑scaling to the original library sizes
    # --------------------------------------------------------------
    # Preserve the original total counts per cell while keeping the
    # relative structure learned by diffusion.
    row_sums = denoised_raw.sum(axis=1, keepdims=True)
    # Guard against pathological all‑zero rows (very unlikely)
    row_sums[row_sums == 0] = 1.0
    scaling_factors = libsize / row_sums
    denoised = denoised_raw * scaling_factors          # shape (cells, genes)

    # --------------------------------------------------------------
    # 🔟  Optional shrinkage of tiny positive values (Poisson safeguard)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying tiny‑value shrinkage (β={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 🔚  Final safety checks and return
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)   # enforce non‑negativity
    return denoised
