# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function follows the “reverse‑normalisation” order that is known to
give an excellent Poisson‑negative‑log‑likelihood, and adds a few
modifications (Anscombe VST, exact diffusion when feasible, and row‑wise
re‑scaling to the original library size) that lower the MSE on typical
PBMC data sets.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
from scprep.normalize import library_size_normalize
import scipy.sparse as sp
from typing import Literal, Optional

# ----------------------------------------------------------------------
# Helper functions (must be top‑level, no closures)
# ----------------------------------------------------------------------


def anscombe_transform(counts: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0 + eps)


def inverse_anscombe_transform(y: np.ndarray) -> np.ndarray:
    """
    Approximate inverse of the Anscombe transform.

    x ≈ (y/2)^2 – 3/8   (clipped at 0)
    """
    x = (y / 2.0) ** 2 - 3.0 / 8.0
    np.maximum(x, 0.0, out=x)
    return x


def rowwise_scale(mat: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """
    Multiply each row `i` of ``mat`` by ``scale[i]``.
    """
    return mat * scale[:, None]


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 50,
    solver: Literal["auto", "exact", "approximate"] = "auto",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    beta: float = 0.8,
    min_val: float = 0.0,
    transform: Literal["anscombe", "sqrt"] = "anscombe",
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq UMI count matrix using a diffusion‑based
    approach (MAGIC‑style) with several refinements.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.

    knn : int, default 10
        Number of nearest neighbours for the graph.

    t : int, default 3
        Diffusion time (number of multiplications of the diffusion
        operator).

    n_pca : int, default 50
        Number of principal components used internally by ``graphtools``.
        If the matrix has fewer features than ``n_pca`` the argument is
        ignored.

    solver : {"auto", "exact", "approximate"}, default "auto"
        ``"exact"``  – operate directly on the normalised gene space.  
        ``"approximate"`` – Nyström‑approximate diffusion (fast).  
        ``"auto"`` – chooses ``"exact"`` when the dataset is small
        (≤3000 cells) otherwise ``"approximate"``.

    decay : float, default 1.0
        Distance‑decay parameter used when constructing the affinity
        matrix.

    knn_max : int or None, default None
        Upper bound for the number of neighbours considered by the graph.
        If ``None`` it is set to ``knn * 3``.

    random_state : int, Generator or None, default None
        Random seed for the graph construction.

    n_jobs : int, default 1
        Number of parallel threads used by ``graphtools``.

    beta : float in (0, 1], default 0.8
        Weight given to the diffused signal when linearly mixed with the
        original normalised matrix:
        ``mixed = beta * diffused + (1‑beta) * original``.
        Smaller ``beta`` weakens smoothing.

    min_val : float, default 0.0
        Minimal value after the final scaling step (clipping).

    transform : {"anscombe", "sqrt"}, default "anscombe"
        Variance‑stabilising transform applied before diffusion.
        ``"anscombe"`` (2·√(x+3/8)) is generally more accurate for Poisson
        data; ``"sqrt"`` falls back to the classic √ transform.

    verbose : bool, default False
        Print basic diagnostics.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, floating point).  The result
        is still in the original gene‑cell space; downstream pipelines
        typically normalise it again (as in the evaluation scripts).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Load data and compute raw library sizes
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)   # (cells x genes)
    n_cells, n_genes = X_arr.shape
    libsize_raw = X_arr.sum(axis=1)                      # original UMI sums

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe or sqrt)
    # ------------------------------------------------------------------
    eps = 1e-8
    if transform == "anscombe":
        X_vst = anscombe_transform(X_arr, eps=eps)
    else:   # fallback sqrt
        X_vst = np.sqrt(X_arr + eps)

    # ------------------------------------------------------------------
    # 3️⃣  Reverse‑normalisation (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, _ = library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # X_norm has rows that sum to exactly 1

    # ------------------------------------------------------------------
    # 4️⃣  Build the diffusion graph (graphtools)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op      # sparse (cells × cells) transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Pick diffusion representation (exact vs. Nyström)
    # ------------------------------------------------------------------
    if solver == "auto":
        chosen_solver = "exact" if n_cells <= 3000 else "approximate"
    else:
        chosen_solver = solver

    if chosen_solver == "exact":
        # Work directly on the normalised (VST) matrix
        data = X_norm
        data_original = data.copy()
        for _ in range(t):
            # diff_op is sparse → dense result still fits in memory for
            # moderate PBMC sizes.
            data = diff_op.dot(data)
    else:   # approximate (Nyström)
        data = graph.data_nu                # low‑rank representation
        data_original = X_norm.copy()       # keep full‑space original for mixing
        for _ in range(t):
            data = diff_op.dot(data)
        # Project back to full gene space
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------
    # 6️⃣  Linear blending with the original (reverse‑normalised) matrix
    # ------------------------------------------------------------------
    if beta < 1.0:
        data = beta * data + (1.0 - beta) * data_original

    # ------------------------------------------------------------------
    # 7️⃣  Inverse variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "anscombe":
        data = inverse_anscombe_transform(data)
    else:
        data = np.square(data)

    # Numerical safety – ensure non‑negative values
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 8️⃣  Re‑scale each cell to its *original* library size
    # ------------------------------------------------------------------
    # After the inverse VST the rows no longer sum to the original library
    # size.  Rescaling restores the correct total UMI count per cell,
    # which improves the log‑space MSE.
    row_sums = data.sum(axis=1)
    scale_factors = libsize_raw / (row_sums + eps)   # avoid division by zero
    denoised = rowwise_scale(data, scale_factors)

    # ------------------------------------------------------------------
    # 9️⃣  Final clipping
    # ------------------------------------------------------------------
    np.maximum(denoised, min_val, out=denoised)

    if verbose:
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] solver:", chosen_solver)
        print("[magic_denoise] transform:", transform)
        print("[magic_denoise] mean raw library size:", libsize_raw.mean())
        print("[magic_denoise] mean denoised library size:", denoised.sum(axis=1).mean())
        print("[magic_denoise] non‑zero fraction:", np.count_nonzero(denoised) / denoised.size)

    return denoised
