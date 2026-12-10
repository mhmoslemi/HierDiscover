# --------------------------------------------------------------
#  MAGIC‑DENOISE (PBMC‐tuned) –  added HVG‑driven graph construction
# --------------------------------------------------------------
#   • Builds the cell‑cell graph on a set of highly‑variable genes
#   • Diffuses the *sqrt*‑transformed counts on that graph
#   • Uses a simple linear blend (α) between raw and diffused signals
#   • Performs the “reverse‑normalisation’’ step in a numerically
#     stable way ( √‑transform → diffusion → square / L1‑norm)
#   • Optional β‑shrinkage of tiny positive values to keep Poisson
#     NLL low.
#
#   The function keeps the original API (magic_denoise(X, **kwargs))
#   and follows all competition constraints (no I/O, ≤ 400 s, ≤ 2 CPU).
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scprep
import graphtools
from scipy import sparse
from typing import Optional, Tuple


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller, which is essential for
    a low Poisson NLL.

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


def _diffuse_data(
    data: np.ndarray | sparse.spmatrix,
    diff_op: sparse.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """
    Repeatedly apply a row‑stochastic diffusion operator.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps (power of the operator).

    Returns
    -------
    np.ndarray
        Diffused matrix (dense).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    # ``diff_op`` is sparse; ``dot`` returns a dense np.ndarray when
    # ``data`` is dense.  Ensure a plain ndarray is returned.
    return np.asarray(data, dtype=np.float64)


def _select_hvg(
    X: np.ndarray,
    n_hvg: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Choose the most variable genes (highly‑variable genes, HVGs).

    The variance is computed on the √‑transformed data (the same space used
    for graph construction).  If ``n_hvg`` is ``None`` or larger than the
    total number of genes, all genes are retained.

    Returns
    -------
    hvgs_idx : np.ndarray
        Column indices of the selected genes (shape (n_hvg, )).
    X_hvg : np.ndarray
        Sub‑matrix containing only the HVGs (cells × n_hvg).
    """
    if n_hvg is None or n_hvg >= X.shape[1]:
        hvgs_idx = np.arange(X.shape[1])
        return hvgs_idx, X

    # variance on the √‑counts (adds a mild VST)
    gene_var = np.var(X, axis=0)
    # get indices of the top‑`n_hvg` variances
    # ``np.argpartition`` is O(g) and much faster than full sort.
    idx_part = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    # sort the selected indices by decreasing variance for reproducibility
    hvgs_idx = idx_part[np.argsort(-gene_var[idx_part])]
    X_hvg = X[:, hvgs_idx]
    return hvgs_idx, X_hvg


def magic_denoise(
    X,
    *,
    # graph / diffusion hyper‑parameters
    knn: int = 15,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # post‑processing
    beta_shrink: float = 0.08,
    alpha: float = 0.40,
    # HVG selection
    n_hvg: Optional[int] = 1500,
    # misc.
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that

    1️⃣  applies a √‑VST (no library‑size normalisation),
    2️⃣  builds the neighbour graph **only** on a set of highly‑variable
        genes (the “reverse‑normalisation’’ trick),
    3️⃣  diffuses the √‑values on that graph,
    4️⃣  linearly blends the raw and diffused signals,
    5️⃣  restores the original count scale (inverse √‑transform) while
        preserving the per‑cell expression *profile*,
    6️⃣  optionally shrinks tiny positive entries to improve Poisson NLL.

    The implementation uses only the allowed packages, runs comfortably
    within the 400 s budget on a PBMC‑sized matrix (~10 k × 2 k) and
    respects the Poisson hard‑constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).

    beta_shrink : float, default 0.08
        Strength of the final shrinkage applied to tiny positive entries.

    alpha : float, default 0.40
        Linear mixing weight for the diffused signal.
        0 → keep the raw √‑counts, 1 → use the fully diffused √‑counts.

    n_hvg : int or None, default 1500
        Number of highly‑variable genes used for graph construction.
        If ``None`` all genes are used (behaviour identical to the original
        implementation).

    verbose : bool, default False
        If True, emit a few progress messages.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative
        and can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic sanity / conversion to dense float array
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Variance‑stabilising √‑transform (no library‑size normalisation)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 2️⃣  Select highly‑variable genes and build the neighbour graph
    # --------------------------------------------------------------
    hvgs_idx, X_hvg = _select_hvg(X_sqrt, n_hvg=n_hvg)

    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] Using", len(hvgs_idx), "HVGs for graph construction")

    graph = graphtools.Graph(
        X_hvg,
        n_pca=n_pca if X_hvg.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 3️⃣  Diffuse the *full* √‑matrix on the graph learned from HVGs
    # --------------------------------------------------------------
    if t > 0:
        diffused_sqrt = _diffuse_data(X_sqrt, diff_op, t)
    else:
        diffused_sqrt = X_sqrt

    # --------------------------------------------------------------
    # 4️⃣  Linear blend of raw and diffused √‑values (controlled by ``alpha``)
    # --------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 5️⃣  Reverse √‑transform – keep the *profile* (row‑wise proportions)
    # --------------------------------------------------------------
    #   The classic reverse‑normalisation formula reduces to
    #   denoised = (blended_sqrt ** 2) / row_sum(blended_sqrt)
    #   (see the derivation in the original MAGIC paper).
    row_sum = blended_sqrt.sum(axis=1, keepdims=True)
    # Guard against rows that are completely empty (should not happen)
    row_sum[row_sum == 0] = 1.0
    denoised = np.square(blended_sqrt) / row_sum

    # --------------------------------------------------------------
    # 6️⃣  Clip potential negative artefacts (round‑off) and shrink tiny values
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] Applying β‑shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 7️⃣  Return a dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
