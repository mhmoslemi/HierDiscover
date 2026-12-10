# --------------------------------------------------------------
#  Reverse‑norm‑sq MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
#  • Anscombe VST (sqrt(x+3/8))
#  • Gene‑wise scaling before diffusion
#  • HVG‑graph built on log‑CPM (reverse‑norm trick)
#  • Diffusion (exact or Nystrom)
#  • Library‑size restoration by **sum‑of‑squares** scaling
#  • Optional tiny‑value shrinkage
# --------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics
from typing import Optional, Any

# ------------------------------------------------------------------
# Helper functions (all top‑level – no closures)
# ------------------------------------------------------------------


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts (non‑negative).

    Returns
    -------
    np.ndarray
        sqrt(X + 3/8)  (float64).
    """
    return np.sqrt(X + 3.0 / 8.0)


def _unanscombe_transform(Y: np.ndarray) -> np.ndarray:
    """
    Approximate inverse of the Anscombe transform.

    For moderate‑to‑large Y we use the unbiased inverse
    (Y**2 + 1/(4*Y**2) - 3/8).  For small Y (Y <= 1) we fall back
    to the simple inverse (Y**2 - 3/8).  The result is forced
    to be non‑negative.

    Parameters
    ----------
    Y : np.ndarray
        Matrix in Anscombe‑transformed space.

    Returns
    -------
    np.ndarray
        Approximation of the original (fractional) counts.
    """
    Y = np.asarray(Y, dtype=np.float64, copy=False)
    out = np.empty_like(Y)

    # simple inverse (stable for small Y)
    simple = Y * Y - 3.0 / 8.0

    # unbiased inverse for Y > 1.0 (reduces bias for larger counts)
    mask = Y > 1.0
    if np.any(mask):
        y = Y[mask]
        out[mask] = y * y + 1.0 / (4.0 * (y * y)) - 3.0 / 8.0

    # fallback for the rest
    out[~mask] = simple[~mask]

    # enforce non‑negativity
    np.maximum(out, 0.0, out=out)
    return out


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress tiny positive entries while leaving larger ones unchanged.

    For each x > 0 the map  x → x²/(x+beta)  is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller – crucial for a low
    Poisson NLL.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative matrix.
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _select_hvg_log_counts(X: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """
    Choose highly‑variable genes after CPM‑log normalisation.
    This is a lightweight proxy for Scanpy's HVG selection.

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
    libsize[libsize == 0] = 1.0
    norm = X / libsize * 1e4                # CPM
    log_norm = np.log1p(norm)

    gene_var = np.var(log_norm, axis=0, ddof=1)

    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])
    # argpartition is O(n) – fast enough for thousands of genes
    top_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    return top_idx


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Repeatedly apply the row‑stochastic diffusion operator.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix to be diffused.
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


# ------------------------------------------------------------------
# Main denoising function
# ------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    beta_shrink: float = 0.05,
    alpha: float = 0.50,
    n_hvg: int = 2000,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs: Any,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion that

    (i)   uses an Anscombe square‑root VST,
    (ii)  builds the neighbour graph on *log‑normalised* highly‑variable genes
          (reverse‑normalisation trick),
    (iii) scales each gene by its empirical standard deviation before diffusion,
    (iv) blends the raw and diffused signal,
    (v) restores the original library‑size scale by scaling on the **sum‑of‑squares**
          of the VST matrix (more faithful than plain row‑normalisation),
    (vi) applies a tiny‑value shrinkage (crucial for the Poisson constraint).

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
        1 → fully diffused).

    n_hvg : int, default 2000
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
    # 2️⃣  HVG selection on log‑normalised data (graph building only)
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
    libsize = X_arr.sum(axis=1, keepdims=True)      # (cells,1)
    libsize[libsize == 0] = 1.0                     # avoid division by 0
    norm = X_arr / libsize * 1e4                    # CPM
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

    # ------------------------------------------------------------------
    # 4️⃣  Gene‑wise scaling (divide by standard deviation)
    # ------------------------------------------------------------------
    gene_std = X_sqrt.std(axis=0, ddof=1)
    gene_std[gene_std == 0] = 1.0                   # guard against all‑zero genes
    X_scaled = X_sqrt / gene_std                    # (cells, genes)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the scaled VST data
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank Nystrom representation (faster on very large data)
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_scaled = graph.inverse_transform(data_to_diffuse, columns=None)
        # Bring back to gene space and undo the STD scaling
        diffused_scaled = diffused_scaled / gene_std
    else:
        diffused_scaled = _diffuse_data(X_scaled, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused scaled VST values
    # ------------------------------------------------------------------
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))               # clip to [0,1]
    blended_scaled = (1.0 - alpha) * X_scaled + alpha * diffused_scaled

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling – back to sqrt‑space
    # ------------------------------------------------------------------
    blended_sqrt = blended_scaled * gene_std        # (cells, genes)

    # ------------------------------------------------------------------
    # 8️⃣  Restore original library sizes **by sum‑of‑squares scaling**
    # ------------------------------------------------------------------
    # squared‑sum for each cell
    sum_sq = np.sum(blended_sqrt ** 2, axis=1, keepdims=True)   # (cells,1)

    # original library sizes (total counts per cell)
    libsize_vec = X_arr.sum(axis=1)[:, None]                    # (cells,1)

    # avoid division‑by‑zero – cells with no transcripts stay zero
    eps = 1e-12
    sum_sq_safe = np.where(sum_sq > eps, sum_sq, eps)

    # scaling factor  c_i = sqrt( libsize_i / sum_sq_i )
    c = np.sqrt(np.maximum(libsize_vec, 0.0) / sum_sq_safe)     # (cells,1)

    # apply the cell‑wise scaling in sqrt‑space
    scaled_sqrt = blended_sqrt * c

    # ------------------------------------------------------------------
    # 9️⃣  Inverse Anscombe (unbiased for moderate/high values)
    # ------------------------------------------------------------------
    denoised = _unanscombe_transform(scaled_sqrt)

    # Ensure non‑negativity (just in case of numerical noise)
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 🔟  Tiny‑value shrinkage (critical for low Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🏁  Return denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
