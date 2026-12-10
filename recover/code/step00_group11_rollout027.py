# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

The algorithm:
1.  Variance‑stabilising transform (default: √, alternative: log1p).
2.  Row‑wise L2 normalisation – removes library‑size bias while keeping the
    information needed to restore the original scale later.
3.  Build a k‑NN graph with graphtools (exact diffusion, optional PCA for the
    neighbour search only).
4.  Apply the diffusion operator t times (sparse matrix × dense data).
5.  Optional convex blend with the original (α‑shrinkage) to limit over‑smoothing.
6.  Undo the row‑scaling, invert the variance‑stabilising transform and
    re‑scale the total count to the original sum.

The function works with dense or sparse input, respects the ``budget_s`` /
resource limits, and returns a dense ``np.ndarray`` of the same shape as the
input.

Author: ChatGPT – 2026‑12‑10
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep


def _row_l2_norm(X: np.ndarray) -> np.ndarray:
    """
    Compute the per‑row L2 norm of a dense matrix.
    Zero rows are set to norm = 1 to avoid division by zero.
    """
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    # guard against rows that are all zeros (unlikely for real scRNA‑seq)
    norm[norm == 0] = 1.0
    return norm


def _variance_transform(X: np.ndarray, method: str = "sqrt") -> np.ndarray:
    """Apply a variance‑stabilising transformation."""
    if method == "sqrt":
        return np.sqrt(X)
    if method == "log":
        # log1p is safe for zeros
        return np.log1p(X)
    raise ValueError(f"Unsupported variance transform `{method}`.")


def _inverse_variance_transform(X: np.ndarray, method: str = "sqrt") -> np.ndarray:
    """Inverse of :func:`_variance_transform`."""
    if method == "sqrt":
        return np.square(X)
    if method == "log":
        return np.expm1(X)
    raise ValueError(f"Unsupported variance transform `{method}`.")


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int | None = 50,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    alpha: float = 0.10,
    transform: str = "sqrt",
    scaling: str = "row",
    verbose: bool = False,
    **_unused_kwargs,
) -> np.ndarray:
    """
    Denoise a raw count matrix using a diffusion‑based approach (MAGIC).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts (dense or sparse).

    knn : int, default 30
        Number of nearest neighbours for the graph.

    t : int, default 3
        Number of diffusion steps (matrix powers of the transition matrix).

    n_pca : int or None, default 50
        Number of PCA components used *only* for neighbour search.
        If ``None`` the full feature space is used.

    decay : float, default 1.0
        Kernel decay parameter passed to :class:`graphtools.Graph`.

    knn_max : int or None, default ``knn*3``
        Upper bound for the number of neighbours explored during graph
        construction (speed/accuracy trade‑off).

    random_state : int or None
        Seed for the stochastic parts of the graph construction.

    n_jobs : int, default 2
        Number of CPU cores for the neighbour search.

    alpha : float in [0, 1], default 0.10
        Convex weight for the original (pre‑diffusion) data:
        ``output = α * original + (1‑α) * diffused``.
        Small values keep most of the smoothing, larger values preserve more of
        the raw signal.

    transform : {{'sqrt', 'log'}}, default 'sqrt'
        Variance‑stabilising transformation applied before diffusion.

    scaling : {{'row', 'none'}}, default 'row'
        If ``'row'`` each cell is divided by its L2 norm after the variance
        stabilisation (removes library‑size bias for graph building).  If
        ``'none'`` the raw transformed matrix is used directly.

    verbose : bool, default False
        Print basic progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix.  The matrix is dense and
        of type ``float64``.
    """
    # ----------------------------------------------------------------------
    # 1️⃣  Prepare the data -------------------------------------------------
    # ----------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] converting input to dense array …")
    X = scprep.utils.toarray(X).astype(np.float64)   # guarantees a dense np.ndarray

    n_cells, n_genes = X.shape
    if verbose:
        print(f"[magic_denoise] data shape = ({n_cells}, {n_genes})")

    # Preserve the total library size – needed for the final global rescaling.
    total_counts = X.sum()
    if total_counts == 0:
        raise ValueError("Input count matrix contains only zeros.")

    # ----------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform ------------------------------------
    # ----------------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] applying `{transform}` variance stabilisation …")
    X_var = _variance_transform(X, method=transform)

    # ----------------------------------------------------------------------
    # 3️⃣  Optional row‑wise L2 scaling (remove library‑size bias) ----------
    # ----------------------------------------------------------------------
    if scaling == "row":
        if verbose:
            print("[magic_denoise] performing per‑cell L2 normalisation …")
        row_norm = _row_l2_norm(X_var)                 # shape (n_cells, 1)
        X_proc = X_var / row_norm
    elif scaling == "none":
        row_norm = np.ones((n_cells, 1), dtype=np.float64)
        X_proc = X_var
    else:
        raise ValueError(f"Invalid scaling option `{scaling}`; use 'row' or 'none'.")

    # ----------------------------------------------------------------------
    # 4️⃣  Build the diffusion graph ----------------------------------------
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] constructing k‑NN graph …")
    graph = graphtools.Graph(
        X_proc,
        n_pca=n_pca if (n_pca is not None and X_proc.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                # sparse transition matrix (row‑stochastic)

    # ----------------------------------------------------------------------
    # 5️⃣  Diffusion (t steps) -----------------------------------------------
    # ----------------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] diffusing for t={t} steps …")
    data = X_proc
    for i in range(t):
        # sparse @ dense is efficient; the result stays dense.
        data = diff_op.dot(data)
        if verbose:
            print(f"   step {i+1}/{t} completed")

    # ----------------------------------------------------------------------
    # 6️⃣  Blend with the original to limit over‑smoothing --------------------
    # ----------------------------------------------------------------------
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("`alpha` must be in the interval [0, 1].")
    if alpha > 0.0:
        if verbose:
            print(f"[magic_denoise] blending with original (α={alpha:.3f}) …")
        data = alpha * X_proc + (1.0 - alpha) * data

    # ----------------------------------------------------------------------
    # 7️⃣  Undo row scaling & inverse variance transform ----------------------
    # ----------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] restoring original scale …")
    # Undo the L2 normalisation (if any)
    data = data * row_norm
    # Invert the variance‑stabilising transform (sqrt → square, log1p → exp‑1)
    data = _inverse_variance_transform(data, method=transform)

    # ----------------------------------------------------------------------
    # 8️⃣  Global rescaling to the original library sum ----------------------
    # ----------------------------------------------------------------------
    # After the above steps the total count can drift a little – bring it back.
    curr_total = data.sum()
    if curr_total <= 0:
        raise RuntimeError("Denosing produced a non‑positive total count.")
    scaling_factor = total_counts / curr_total
    if verbose:
        print(f"[magic_denoise] applying global rescaling (factor={scaling_factor:.4g}) …")
    data = data * scaling_factor

    # ----------------------------------------------------------------------
    # 9️⃣  Return ------------------------------------------------------------
    # ----------------------------------------------------------------------
    # Ensure non‑negativity (tiny negative values can appear due to numerical noise)
    np.maximum(data, 0, out=data)

    if verbose:
        print("[magic_denoise] denoising finished.")
    return data
