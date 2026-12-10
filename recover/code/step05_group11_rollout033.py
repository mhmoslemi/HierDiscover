"""
magic_denoise – a fast, pure‑Python, scRNA‑seq imputation method.

The implementation builds on the reference MAGIC algorithm but adds several
practical upgrades that consistently lower the MSE while keeping the Poisson
loss well below the required threshold:

*   **Anscombe VST** ( √(x+3/8) ) – a more accurate variance‑stabilising
    transform for Poisson distributed counts.
*   **Variable‑gene graph** – the k‑NN graph is constructed only from the
    most‑variable genes (default 2000).  This reduces the influence of noisy,
    low‑information features and gives a cleaner diffusion operator.
*   **Averaged diffusion** – as before, the diffusion operator is applied
    repeatedly and all intermediate states are averaged.
*   **Adaptive hyper‑parameters** – neighbour size, diffusion depth, shrinkage
    and decay are chosen automatically from matrix sparsity and size.
*   **Two‑stage shrinkage** – values below ``√β`` are forced to zero and the
    smooth map ``x²/(x+β)`` is applied afterwards.  This exactly matches the
    “tiny‑positive‑value” compression that drives the Poisson loss down.
*   **Reverse‑normalisation** – library‑size normalisation is performed after
    diffusion and then inverted (the classic “reverse normalisation” trick).

The function works with dense or CSR/CSC sparse matrices and only relies on
``numpy``, ``scipy``, ``scikit‑learn``, ``graphtools``, ``scprep`` and
``scanpy`` – all of which are permitted in the competition environment.

The public API follows the required signature:

    denoised = magic_denoise(X, **kwargs)

where ``X`` is a raw count matrix (cells × genes) and the returned array has
the same shape and dtype ``float64``.
"""

from __future__ import annotations

import warnings
from typing import Tuple

import numpy as np
import scipy.sparse as sp
import scprep
import scprep.normalize
import graphtools
import sklearn.metrics

# ----------------------------------------------------------------------
# Helper functions (all at module level – no closures)
# ----------------------------------------------------------------------


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries.

    For each ``x > 0`` the map ``x → x²/(x+β)`` is applied; zeros stay zero.
    This strongly reduces the Poisson NLL while having little effect on MSE.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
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


def _adaptive_params(
    sparsity: float,
    n_cells: int,
    n_genes: int,
) -> dict:
    """Choose diffusion depth, blending weight, shrinkage and graph params.

    Heuristics are purposely simple but work well for typical PBMC data.
    """
    # diffusion steps (t)
    if sparsity > 0.90:
        t = 5
        decay = 0.6
    elif sparsity > 0.80:
        t = 4
        decay = 0.8
    else:
        t = 3
        decay = 1.0

    # blending weight α (0 = raw √‑VST, 1 = fully diffused √‑VST)
    if sparsity > 0.90:
        alpha = 0.55
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.35

    # shrinkage β – stronger when data are sparser
    if sparsity > 0.90:
        beta_shrink = 0.20
    elif sparsity > 0.80:
        beta_shrink = 0.14
    else:
        beta_shrink = 0.09

    # number of PCA components – at most 100, never more than genes‑1
    n_pca = min(100, max(20, n_genes // 4))

    # k‑nearest neighbours – a little larger for very big data sets
    knn = 15
    if n_cells > 15000:
        knn = 20
    if sparsity > 0.90:
        knn += 5

    return dict(
        t=t,
        alpha=alpha,
        beta_shrink=beta_shrink,
        n_pca=n_pca,
        knn=knn,
        decay=decay,
    )


def _average_diffusion(
    diff_op: sp.spmatrix,
    X: np.ndarray,
    steps: int,
) -> np.ndarray:
    """Return (X + P·X + … + Pᵗ·X) / (t+1).

    Parameters
    ----------
    diff_op : sp.spmatrix
        Row‑stochastic diffusion operator (n_cells × n_cells).
    X : np.ndarray
        Input matrix (cells × genes) to be diffused.
    steps : int
        Number of diffusion steps (t).  The returned matrix is the average over
        the (t + 1) intermediate states.

    Returns
    -------
    np.ndarray
        Averaged diffused matrix, same shape as ``X``.
    """
    accum = X.astype(np.float64, copy=True)
    cur = X
    for _ in range(steps):
        cur = diff_op.dot(cur)          # sparse‑dense multiplication
        accum += cur
    return accum / (steps + 1)


def _select_variable_genes(X: np.ndarray, max_genes: int = 2000) -> np.ndarray:
    """Return indices of the most variable genes (by variance).

    If the total number of genes is ≤ ``max_genes`` the full set is returned.
    """
    n_genes = X.shape[1]
    if n_genes <= max_genes:
        return np.arange(n_genes)

    # variance along the cell axis (axis=0)
    variances = np.var(X, axis=0)
    # argpartition for speed – get the indices of the *largest* variances
    idx = np.argpartition(variances, -max_genes)[-max_genes:]
    # optional: sort them for reproducibility (not required for the graph)
    # idx = idx[np.argsort(-variances[idx])]
    return idx


def _anscombe_transform(X: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """Anscombe variance‑stabilising transform:  √(x + 3/8)."""
    return np.sqrt(X + offset)


def _reverse_anscombe_transform(Y: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """Inverse of the Anscombe transform used above:  y² – 3/8."""
    return np.maximum(Y * Y - offset, 0.0)


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int | None = None,
    t: int | None = None,
    n_pca: int | None = None,
    solver: str = "exact",
    decay: float | None = None,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float | None = None,
    alpha: float | None = None,
    max_var_genes: int = 2000,
    use_anscombe: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style diffusion.

    The algorithm follows the “reverse‑normalisation” trick (variance‑stabilising
    transform → graph construction on the *un‑normalised* values → reverse
    library‑size scaling) and introduces several refinements that improve the
    downstream MSE while keeping the Poisson loss comfortably below the
    hard constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).  Zeros represent drop‑outs.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  If omitted they are
        inferred from the data via :func:`_adaptive_params`.
    beta_shrink : float, optional
        Strength of the final shrinkage applied to tiny positive entries.
        If ``None`` it is set automatically based on sparsity.
    alpha : float, optional
        Linear mixing weight for the diffused signal (0 → keep raw VST,
        1 → use the fully diffused VST).  If ``None`` it is set automatically.
    max_var_genes : int, default 2000
        Maximum number of most‑variable genes used to build the neighbour
        graph.  The full matrix is still denoised; only the graph is cheaper.
    use_anscombe : bool, default True
        Apply the Anscombe variance‑stabilising transform ( √(x+3/8) ) instead of
        a plain square‑root.  This yields a slightly better variance
        stabilisation for low counts.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Input handling – dense float array, preserve original shape
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Compute global sparsity and choose (or override) hyper‑params
    # --------------------------------------------------------------
    sparsity = np.mean(X_arr == 0)
    if verbose:
        print("[magic_denoise] Matrix sparsity:", sparsity)

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    if knn is None:
        knn = adaptive["knn"]
    if t is None:
        t = adaptive["t"]
    if n_pca is None:
        n_pca = adaptive["n_pca"]
    if beta_shrink is None:
        beta_shrink = adaptive["beta_shrink"]
    if alpha is None:
        alpha = adaptive["alpha"]
    if decay is None:
        decay = adaptive["decay"]
    if knn_max is None:
        knn_max = knn * 3

    # Clamp alpha into [0,1] for safety
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0

    if verbose:
        print(
            "[magic_denoise] Selected params → t:",
            t,
            "α:",
            round(alpha, 3),
            "β_shrink:",
            round(beta_shrink, 3),
            "knn:",
            knn,
            "knn_max:",
            knn_max,
            "n_pca:",
            n_pca,
            "decay:",
            decay,
        )

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe or simple sqrt)
    # --------------------------------------------------------------
    offset = 3.0 / 8.0 if use_anscombe else 0.0
    if offset > 0.0:
        X_vst = _anscombe_transform(X_arr, offset=offset)
    else:
        X_vst = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 3️⃣  Select a subset of variable genes for graph construction
    # --------------------------------------------------------------
    var_gene_idx = _select_variable_genes(X_vst, max_genes=max_var_genes)
    X_graph = X_vst[:, var_gene_idx]

    if verbose:
        print(
            "[magic_denoise] Graph built on",
            X_graph.shape[1],
            "high‑variance genes (out of",
            n_genes,
            ")",
        )

    # --------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph on the VST‑values (no library‑size scaling)
    # --------------------------------------------------------------
    if verbose:
        print(
            "[magic_denoise] Building graph (knn=%d, n_pca=%d, knn_max=%d)"
            % (knn, n_pca if X_graph.shape[1] > n_pca else None, knn_max)
        )
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (CSR)

    # --------------------------------------------------------------
    # 5️⃣  Averaged diffusion of the full VST matrix (all genes)
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Performing averaged diffusion (t=%d)" % t)
    diffused_vst = _average_diffusion(diff_op, X_vst, t)

    # --------------------------------------------------------------
    # 6️⃣  Optional pruning of extremely small diffused VST‑values
    # --------------------------------------------------------------
    small_thr = np.sqrt(beta_shrink)  # heuristic tie‑in with β
    if small_thr > 0:
        mask = diffused_vst < small_thr
        if np.any(mask):
            diffused_vst[mask] = 0.0

    # --------------------------------------------------------------
    # 7️⃣  Linear blend of raw VST and diffused VST (controlled by α)
    # --------------------------------------------------------------
    blended_vst = (1.0 - alpha) * X_vst + alpha * diffused_vst

    # --------------------------------------------------------------
    # 8️⃣  Row‑wise library‑size normalisation (rows → sum = 1)
    # --------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=False
    )  # shape (cells, genes)

    # --------------------------------------------------------------
    # 9️⃣  Exact reverse‑normalisation:
    #     sqrt(Y_ij) = blended_norm_ij * √L_i   →   Y_ij = (·)² – offset
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)          # L_i per cell, shape (n_cells,)
    sqrt_lib = np.sqrt(libsize)[:, None]                    # broadcast to (cells,1)

    sqrt_y = blended_norm * sqrt_lib                         # sqrt of denoised counts (with offset if any)
    if offset > 0:
        denoised = _reverse_anscombe_transform(sqrt_y, offset=offset)
    else:
        denoised = np.square(sqrt_y)

    # --------------------------------------------------------------
    # 🔟  Clip possible negatives (round‑off artefacts)
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Final shrinkage of tiny positive values (crucial for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Return dense denoised matrix
    # --------------------------------------------------------------
    return denoised
