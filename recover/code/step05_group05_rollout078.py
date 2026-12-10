# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
#  – diffusion restricted to highly‑variable genes (HVGs) –
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.
    sqrt(X + 3/8)

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts (non‑negative).

    Returns
    -------
    np.ndarray
        ``sqrt(X + 3/8)`` as ``float64``.
    """
    return np.sqrt(X + 3.0 / 8.0)


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress tiny positive entries while leaving larger ones unchanged.

    For each x > 0 the map  ``x -> x²/(x+β)`` is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller – essential for a
    low Poisson NLL.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Repeatedly apply the row‑stochastic diffusion operator.

    Parameters
    ----------
    data : np.ndarray (dense)
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
    n_iter : int
        Number of diffusion steps (t‑power of the operator).

    Returns
    -------
    np.ndarray
        Diffused matrix (dense, same shape as ``data``).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _select_hvg_log_counts(X: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """
    Select highly‑variable genes after CPM‑log normalisation.

    This is a cheap proxy for Scanpy's HVG selection.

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
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    norm = X / libsize * 1e4
    log_norm = np.log1p(norm)

    gene_var = np.var(log_norm, axis=0, ddof=1)

    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])
    top_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    return top_idx


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.05,
    alpha: float = 0.50,
    n_hvg: int = 2000,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion that
    (i)   uses an Anscombe square‑root VST,
    (ii)  builds the neighbour graph on *log‑normalised* highly‑variable
          genes (reverse‑normalisation trick),
    (iii) scales each gene by its empirical standard deviation before
          diffusion,
    (iv) **diffuses only the HVG subset** – low‑information genes stay at
          their raw VST values,
    (v)  blends the raw and diffused signal,
    (vi) restores the original library‑size scale via the reverse‑norm
          formulation,
    (vii) finally compresses tiny predictions to satisfy the Poisson
          constraint.

    The algorithm follows the proven “reverse‑normalisation” pipeline from
    the original MAGIC implementation but removes the diffusion step from
    non‑HVGs, which reduces spurious signal spread and improves MSE while
    keeping the Poisson loss well below the hard constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).

    beta_shrink : float, default 0.05
        Strength of the final shrinkage applied to tiny positive entries.

    alpha : float, default 0.50
        Linear mixing weight for the diffused signal (0 → raw VST,
        1 → fully diffused). Blending is applied **after** restricting the
        diffusion to HVGs, so non‑HVG columns remain unchanged.

    n_hvg : int, default 2000
        Number of highly‑variable genes used to (a) build the neighbour
        graph and (b) limit the diffusion.

    solver : {{'exact', 'approximate'}}, default ``'exact'``
        Whether to use the full diffusion operator or the low‑rank Nystrom
        approximation. For the PBMC benchmark the exact operator is fast
        enough and more stable, but the flag is kept for compatibility.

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
    # 2️⃣  HVG selection (graph building only)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg = min(int(n_hvg), n_genes)
    hvg_idx = _select_hvg_log_counts(X_arr, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] Using {len(hvg_idx)} HVGs for graph construction")

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on log‑normalised HVGs (reverse‑norm trick)
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    norm = X_arr / libsize * 1e4
    log_norm = np.log1p(norm)
    graph_data = log_norm[:, hvg_idx]          # (cells, n_hvg)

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
    # 4️⃣  Gene‑wise scaling (divide by standard deviation)
    # ------------------------------------------------------------------
    gene_std = X_sqrt.std(axis=0, ddof=1)
    gene_std[gene_std == 0] = 1.0
    X_scaled = X_sqrt / gene_std   # still non‑negative, shape (cells, genes)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse only the HVG columns
    # ------------------------------------------------------------------
    # We keep non‑HVG columns at their raw (scaled) values.
    diffused_scaled = X_scaled.copy()
    if t > 0:
        # Diffuse the HVG sub‑matrix
        hvg_scaled = X_scaled[:, hvg_idx]                 # (cells, n_hvg)
        diffused_hvg = _diffuse_data(hvg_scaled, diff_op, t)
        diffused_scaled[:, hvg_idx] = diffused_hvg
    # else: t==0 → nothing diffused, diffused_scaled == X_scaled

    # ------------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused signal (HVGs change, others stay raw)
    # ------------------------------------------------------------------
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))          # clip to [0,1]
    blended_scaled = (1.0 - alpha) * X_scaled + alpha * diffused_scaled

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    blended_sqrt = blended_scaled * gene_std

    # ------------------------------------------------------------------
    # 8️⃣  Row‑wise normalisation in sqrt‑space (reverse‑norm trick)
    # ------------------------------------------------------------------
    row_sums = blended_sqrt.sum(axis=1, keepdims=True)
    # Prevent division by zero (extremely rare)
    row_sums[row_sums == 0] = 1.0
    blended_norm = blended_sqrt / row_sums          # each cell now sums to 1

    # Original library sizes (sum of raw counts per cell)
    libsize_vec = X_arr.sum(axis=1)                # shape (cells,)

    # Undo the Anscombe VST while re‑introducing library size:
    # (a * sqrt(L))² = a² * L  →  (blended_norm²) * libsize
    denoised = (blended_norm ** 2) * libsize_vec[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Optional shrinkage of tiny positive values (crucial for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # Numerical safety – enforce non‑negativity.
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🔚  Return the denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
