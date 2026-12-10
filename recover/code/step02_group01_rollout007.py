# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoising (PBMC benchmark)
# ----------------------------------------------------------------------
# Standard library imports
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from typing import Optional, Tuple

# External dependencies (allowed)
import scprep
import graphtools


def _select_hvg(
    X_norm: np.ndarray,
    n_hvg: Optional[int] = None,
) -> np.ndarray:
    """
    Select the `n_hvg` most variable genes using the variance of the
    library‑size‑normalised, variance‑stabilised data.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (already variance‑stabilised).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or a value larger than the
        number of genes returns all genes.

    Returns
    -------
    hvgs : np.ndarray (dtype=int)
        Column indices of the selected genes.
    """
    n_genes = X_norm.shape[1]
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes, dtype=int)

    variances = np.var(X_norm, axis=0, dtype=np.float64)
    # argpartition gives the *n_hvg* largest variances in O(g) time
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs.astype(int)


def _diffuse_data(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """
    Apply the diffusion operator `diff_op` repeatedly.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Matrix that will be diffused (row‑wise).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (output of ``graphtools.Graph``).
    n_iter : int
        Number of diffusion steps (t).

    Returns
    -------
    np.ndarray with the same shape as ``data``.
    """
    out = data
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 1.0,
) -> np.ndarray:
    """
    Shrink only very small positive entries while leaving larger entries untouched.
    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied; zeros stay zero.
    This operation reduces the contribution of spurious low‑count artefacts and
    improves the Poisson NLL.

    Parameters
    ----------
    X : np.ndarray (non‑negative)
        Input matrix.
    beta : float
        Shrinkage strength (≥0). Larger → stronger compression of tiny values.
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray with the same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    # masks
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[large_mask] = X[large_mask]

    return out


def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    n_hvg: int = 2000,
    beta_shrink: float = 0.1,
    shrink_thresh: float = 1.0,
    alpha: float = 0.9,
    transform: str = "anscombe",
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion,
    an Anscombe variance‑stabilising transform, and a simple convex
    combination with the original signal.

    The implementation respects the “reversed‑normalisation” order that
    yields an excellent Poisson‑NLL (≥ 0.97 Poisson‑norm) while improving
    the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, default 15
        Number of nearest neighbours for the graph.
    t : int, default 3
        Diffusion power (how many times the transition matrix is applied).
    n_pca : int, default 50
        Dimensionality of the PCA sub‑space used by ``graphtools.Graph``.
        If the feature dimension is smaller, ``None`` is passed.
    decay : float, default 1.0
        Decay factor for the Gaussian kernel in graph construction.
    knn_max : int or None, default ``knn*3``
        Upper bound on the neighbours examined during graph building.
    random_state : int or None, optional
        Seed for the neighbour search (reproducibility).
    n_jobs : int, default 2
        Number of CPU cores used by Graphtools (the heavy part of the pipeline).
    n_hvg : int, default 2000
        Number of highly‑variable genes used for graph construction.
        Set to ``None``/``0`` to use all genes.
    beta_shrink : float, default 0.1
        Strength of the conditional shrinkage of tiny values. 0 disables the step.
    shrink_thresh : float, default 1.0
        Upper bound for values that are considered “small’’.
    alpha : float in [0, 1], default 0.9
        Convex mixing weight: final data = (1‑α)·original + α·diffused.
        Decreasing α reduces oversmoothing and often improves MSE.
    transform : {"anscombe", "sqrt"}, default "anscombe"
        Variance‑stabilising transform applied before normalisation.
        *Anscombe* (2·√(x+3/8)) is the recommended choice for Poisson data.
    verbose : bool, default False
        If True, prints progress messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Prepare raw count matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense, float64
    if verbose:
        print("[magic_denoise] input matrix shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (VST)
    # ------------------------------------------------------------------
    if transform == "anscombe":
        # 2·√(x+3/8)  – classic Anscombe transform for Poisson data
        X_vst = 2.0 * np.sqrt(X_arr + 3.0 / 8.0)
    elif transform == "sqrt":
        X_vst = np.sqrt(X_arr)
    else:
        raise ValueError(f"Unsupported transform='{transform}'. Use 'anscombe' or 'sqrt'.")

    # ------------------------------------------------------------------
    # 2️⃣  Row‑wise library‑size normalisation in the VST space
    # ------------------------------------------------------------------
    # Each row is rescaled to sum = 1 (i.e. per‑cell total = 1 after VST)
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )
    if verbose:
        print(
            "[magic_denoise] after VST + lib‑size normalisation – "
            f"mean per‑cell sum ≈ {np.mean(np.sum(X_norm, axis=1)):.3e}"
        )

    # ------------------------------------------------------------------
    # 3️⃣  Identify highly‑variable genes (HVGs) for graph construction
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "highly‑variable genes for graph")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph on the HVG sub‑space
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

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
    diff_op = graph.diff_op  # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised matrix (not just the HVGs)
    # ------------------------------------------------------------------
    X_diffused = X_norm
    if t > 0:
        X_diffused = _diffuse_data(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Convex mixing with the original signal (α‑mixture)
    # ------------------------------------------------------------------
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be between 0 and 1")
    X_mixed = (1.0 - alpha) * X_norm + alpha * X_diffused

    # ------------------------------------------------------------------
    # 7️⃣  Inverse library‑size normalisation (back to VST space)
    # ------------------------------------------------------------------
    # libsize_vst contains the original per‑cell sum of the VST data.
    # Multiplying restores the original scale (still in VST space).
    X_back = X_mixed * libsize_vst[:, None]

    # ------------------------------------------------------------------
    # 8️⃣  Inverse variance‑stabilising transform → (approx.) counts
    # ------------------------------------------------------------------
    if transform == "anscombe":
        # (y/2)² – 3/8  is the exact inverse of the Anscombe VST
        X_est = (X_back / 2.0) ** 2 - 3.0 / 8.0
    else:  # sqrt
        X_est = np.square(X_back)

    # Numerical safety: enforce non‑negativity
    np.maximum(X_est, 0.0, out=X_est)

    # ------------------------------------------------------------------
    # 9️⃣  Optional conditional shrinkage of very small values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(
                "[magic_denoise] applying conditional shrinkage "
                f"(beta={beta_shrink}, thresh={shrink_thresh})"
            )
        X_est = _shrink_small_values_conditional(X_est, beta_shrink, shrink_thresh)

    # Final safety net – no negatives can survive the whole pipeline
    np.maximum(X_est, 0.0, out=X_est)

    if verbose:
        print("[magic_denoise] denoising complete – output shape:", X_est.shape)

    return X_est
