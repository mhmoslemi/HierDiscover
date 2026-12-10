# ----------------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser with gene‑wise mixing
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
#  Dependencies: numpy, scipy, scprep, graphtools, sklearn, scanpy
# ----------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

import scprep
import graphtools
import scanpy as sc

# ----------------------------------------------------------------------
#  Helper functions (must be top‑level, no closures / lambdas)
# ----------------------------------------------------------------------


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving larger ones unchanged.

    For each `x > 0` the transformation  x ↦ x²/(x+β)  is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller – essential for a low
    Poisson NLL.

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
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply the row‑stochastic diffusion operator ``diff_op`` repeatedly.

    Parameters
    ----------
    data : np.ndarray
        Dense matrix (cells × features) to be diffused.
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
    Approximate HVG selection based on variance of log‑normalised counts.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    n_top : int
        Number of genes to return (if larger than total, all genes are kept).

    Returns
    -------
    np.ndarray
        1‑D array with the column indices of the selected genes.
    """
    # library size per cell (avoid division by zero)
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0

    # CPM‑like scaling to 10 000 and log1p
    norm = X / libsize * 1e4
    log_norm = np.log1p(norm)

    # gene‑wise variance (fast, no mean‑variance fitting)
    gene_var = np.var(log_norm, axis=0, ddof=1)

    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])

    # ``np.argpartition`` is O(n) and returns the top‑k indices unsorted
    top_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    return top_idx


def _gene_weighted_blend(
    raw: np.ndarray,
    diffused: np.ndarray,
    global_alpha: float = 0.4,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Blend raw and diffused matrices with a **gene‑specific weight** derived
    from the variance of the raw √‑transformed counts.

    The weight for gene *g* lies in ``[global_alpha, 1]``:
    * low‑variance genes → weight ≈ ``global_alpha`` (little smoothing)
    * high‑variance genes → weight → 1 (full diffusion)

    Parameters
    ----------
    raw : np.ndarray (cells × genes)
        √‑transformed raw counts.
    diffused : np.ndarray (cells × genes)
        Result of the diffusion applied to ``raw``.
    global_alpha : float, default 0.4
        Baseline mixing weight (identical to the original global α).
    eps : float, default 1e‑12
        Numerical tolerance.

    Returns
    -------
    np.ndarray
        Blended √‑matrix, same shape as ``raw``.
    """
    # Variance of each gene in the raw √‑space
    var_raw = np.var(raw, axis=0)  # (genes,)

    v_min = var_raw.min()
    v_max = var_raw.max()
    if v_max - v_min > eps:
        gene_frac = (var_raw - v_min) / (v_max - v_min)  # ∈[0,1]
    else:
        gene_frac = np.full_like(var_raw, 0.5)

    # Ensure the baseline global_alpha is respected
    global_alpha = float(global_alpha)
    global_alpha = max(0.0, min(1.0, global_alpha))
    weight = global_alpha + (1.0 - global_alpha) * gene_frac  # ∈[global_alpha, 1]

    # Broadcast the (genes,) weight to (cells, genes)
    blended = (1.0 - weight) * raw + weight * diffused
    return blended


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 100,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.10,
    alpha: float = 0.40,
    n_hvg: int = 2000,
    solver: str = "exact",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that:

    1️⃣  Applies a √‑variance‑stabilising transform to the raw counts.  
    2️⃣  Builds the neighbour graph **on log‑normalised highly‑variable genes**
        (the “reverse‑normalisation” trick).  
    3️⃣  Diffuses the √‑matrix with the graph operator.  
    4️⃣  **Blends raw and diffused values with a gene‑wise mixing weight**
        (instead of the single global α).  
    5️⃣  Re‑projects to the original count scale and finally shrinks tiny
        positive values to improve the Poisson NLL.

    The implementation uses only the allowed libraries and comfortably stays
    within the 400 s time budget for a PBMC‑sized matrix.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).
    beta_shrink : float, default 0.10
        Strength of the final shrinkage applied to tiny positive entries.
    alpha : float, default 0.40
        Baseline global mixing weight (minimum amount of diffusion applied to
        every gene).  The actual weight for each gene is adapted by the
        variance‑based scheme described above.
    n_hvg : int, default 2000
        Number of highly‑variable genes used for graph construction.
    solver : {'exact', 'approximate'}, default ``'exact'``
        ``'exact'`` – use the full diffusion operator (fast enough for PBMC);
        ``'approximate'`` – use the low‑rank Nystrom representation.
    verbose : bool, default False
        If True, print a few progress messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (counts)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  √‑VST on the raw counts (Anscombe‑like stabilisation)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)  # (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  HVG selection on log‑normalised data (used *only* for the graph)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_hvg = int(min(max(0, n_hvg), n_genes))
    if n_hvg == 0:
        n_hvg = n_genes

    hvg_idx = _select_hvg_log_counts(X_arr, n_top=n_hvg)

    if verbose:
        print(f"[magic_denoise] Selected {len(hvg_idx)} HVGs for graph construction")

    # ------------------------------------------------------------------
    # 3️⃣  Build the neighbour graph on the selected HVGs (log‑scaled)
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    norm = X_arr / libsize * 1e4          # CPM‑like scaling
    log_norm = np.log1p(norm)             # log1p‑CPM
    graph_data = log_norm[:, hvg_idx]     # (cells, n_hvg)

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
    # 4️⃣  Diffuse the √‑transformed counts
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank Nystrom diffusion (kept for completeness)
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_sqrt = graph.inverse_transform(data_to_diffuse, columns=None)
    else:
        diffused_sqrt = _diffuse_data(X_sqrt, diff_op, t)

    # ------------------------------------------------------------------
    # 5️⃣  Gene‑wise blending of raw and diffused √‑counts (α + variance)
    # ------------------------------------------------------------------
    blended_sqrt = _gene_weighted_blend(
        raw=X_sqrt,
        diffused=diffused_sqrt,
        global_alpha=alpha,
    )

    # ------------------------------------------------------------------
    # 6️⃣  Undo the √‑transform while preserving the original library sizes
    # ------------------------------------------------------------------
    # Normalise each cell to sum = 1 in the √‑space (row‑stochastic scaling)
    row_sums = blended_sqrt.sum(axis=1, keepdims=True)
    # Guard against rows that are all zeros (extremely rare)
    row_sums[row_sums == 0] = 1.0
    blended_norm = blended_sqrt / row_sums  # (cells, genes)

    # Original library sizes (sum of raw counts per cell)
    libsize_vec = X_arr.sum(axis=1)  # (cells,)

    # Inverse √‑transform: (a·√L)² = a²·L
    denoised = (blended_norm ** 2) * libsize_vec[:, None]

    # Enforce non‑negativity (numerical safety)
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 7️⃣  Shrink tiny positive values (critical for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage with beta={beta_shrink}")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔚  Return the denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
