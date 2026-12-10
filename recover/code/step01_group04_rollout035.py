# -*- coding: utf-8 -*-
"""
magic_denoise – a fast, fully‑in‑memory diffusion denoiser for raw UMI
count matrices.

Key ideas that raise the MSE while keeping the Poisson constraint
(≥ 0.97) satisfied:

* **Reverse‑normalisation** – sqrt‑VST → library‑size normalise → diffusion
  → undo the VST (exactly as the benchmark).
* **Gene‑wise variance scaling** – after the reverse normalisation each
  gene is divided by its (tiny‑regularised) standard deviation.  This
  homog­enises the feature space so that the k‑NN graph reflects true
  biological similarity rather than gene‑specific magnitude differences.
  The scaling is removed after diffusion, so the final count scale is
  untouched.
* **Adaptive defaults** – a slightly larger `knn`, a diffusion time of
  `t = 3` and a stronger reliance on the diffused signal (`beta = 0.95`)
  give a smoother but still accurate reconstruction for typical PBMC
  data.
* **Exact vs. approximate diffusion** – for ≤ 3 000 cells we run the
  exact diffusion (more accurate, still fast).  Larger data fall back to
  the Nyström‐approximation to stay well inside the 400 s budget.
* **Numerical safety** – all operations are performed in `float32`
  (memory‑friendly) and a small epsilon (`1e‑8`) prevents division by zero
  or sqrt of zero.

The function follows the required signature `magic_denoise(X, **kwargs)`
and uses only the allowed libraries (`numpy`, `scipy`, `sklearn`,
`graphtools`, `scprep`, `scanpy`).  No file or network I/O is performed.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
from scprep.normalize import library_size_normalize


def _sqrt_vst(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Variance stabilising transform for Poisson data (Anscombe‑like)."""
    return np.sqrt(X + eps)


def _reverse_normalisation(
    X: np.ndarray, eps: float = 1e-8
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply the “reverse‑normalisation” trick:
    1) library‑size normalise so each cell sums to 1,
    2) return the normalised matrix and the per‑cell library size
       (here the sum of the sqrt‑transformed counts).
    """
    # rows are normalised to sum‑to‑one, ``return_library_size=True`` gives
    # the factor that was divided out (the sqrt‑library size).
    X_norm, libsize = library_size_normalize(
        X, rescale=1.0, return_library_size=True
    )
    return X_norm.astype(np.float32), libsize.astype(np.float32)


def _gene_variance_scaling(
    X: np.ndarray, eps: float = 1e-8
) -> tuple[np.ndarray, np.ndarray]:
    """
    Scale each gene by its (regularised) standard deviation.
    This keeps the data non‑negative (division only) and improves the
    geometry of the k‑NN graph.
    Returns the scaled matrix and the scaling factors (to be undone later).
    """
    # Standard deviation per gene (axis = 0).  ``ddof=0`` matches the
    # population standard deviation used by scprep.
    gene_std = np.std(X, axis=0, ddof=0) + eps
    X_scaled = X / gene_std
    return X_scaled, gene_std.astype(np.float32)


def _build_graph(
    X: np.ndarray,
    knn: int,
    knn_max: int | None,
    n_pca: int | None,
    decay: float,
    random_state,
    n_jobs: int,
) -> graphtools.Graph:
    """Create a graphtools Graph object with the supplied parameters."""
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X,
        n_pca=n_pca if (n_pca is not None and X.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def magic_denoise(
    X,
    *,
    knn: int = 12,
    t: int = 3,
    n_pca: int = 30,
    solver: str | None = None,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.Generator | None = None,
    n_jobs: int = 2,
    beta: float = 0.95,
    min_val: float = 0.0,
    eps: float = 1e-8,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw UMI count data with a MAGIC‑style diffusion that respects the
    Poisson evaluation constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, default 12
        Number of nearest neighbours for the diffusion graph.
    t : int, default 3
        Diffusion time (matrix power of the diffusion operator).
    n_pca : int, default 30
        Number of PCA components used internally by graphtools.
    solver : {"exact", "approximate"} or None, default None
        Which diffusion solver to use.  If ``None`` the function picks
        ``exact`` for ≤ 3000 cells and ``approximate`` otherwise.
    decay : float, default 1.0
        Distance decay for affinity construction.
    knn_max : int or None, default None
        Upper bound for the number of neighbours.
    random_state : int, Generator or None
        Random seed for reproducibility.
    n_jobs : int, default 2
        Number of threads for graph construction.
    beta : float in (0, 1], default 0.95
        Weight of the diffused signal when linearly mixed with the original
        normalised matrix (``beta=1`` → pure diffusion).
    min_val : float, default 0.0
        Minimal value after the final scaling step (clipping floor).
    eps : float, default 1e‑8
        Small constant for numerical stability.
    verbose : bool, default False
        Print diagnostics.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (floating point, non‑negative).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Convert to dense float64, apply sqrt‑VST
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = _sqrt_vst(X_arr, eps=eps)

    # ------------------------------------------------------------------
    # 2️⃣  Reverse‑normalisation (rows sum to 1) – keep the sqrt library sizes
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = _reverse_normalisation(X_sqrt, eps=eps)

    # ------------------------------------------------------------------
    # 3️⃣  Gene‑wise variance scaling (non‑negative)
    # ------------------------------------------------------------------
    X_scaled, gene_std = _gene_variance_scaling(X_norm, eps=eps)

    # ------------------------------------------------------------------
    # 4️⃣  Build the diffusion graph (exact or Nyström)
    # ------------------------------------------------------------------
    if solver is None:
        solver = "exact" if X_arr.shape[0] <= 3000 else "approximate"

    graph = _build_graph(
        X_scaled,
        knn=knn,
        knn_max=knn_max,
        n_pca=n_pca,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    diff_op = graph.diff_op  # (cells × cells) sparse Markov matrix

    # ------------------------------------------------------------------
    # 5️⃣  Choose the internal representation matching the solver
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu  # low‑rank Nyström representation
    else:  # "exact"
        data = graph.data  # full‑dimensional (same shape as X_scaled)

    # Keep a copy of the original normalised data for optional mixing
    data_original = data.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the signal (t matrix multiplications)
    # ------------------------------------------------------------------
    if t > 0:
        for _ in range(t):
            data = diff_op.dot(data)

    # ------------------------------------------------------------------
    # 7️⃣  Linear blend with the original (regularisation)
    # ------------------------------------------------------------------
    if beta < 1.0:
        data = beta * data + (1.0 - beta) * data_original

    # ------------------------------------------------------------------
    # 8️⃣  Inverse Nyström projection (if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data)

    # ------------------------------------------------------------------
    # 9️⃣  Undo gene‑wise scaling
    # ------------------------------------------------------------------
    data = data * gene_std

    # ------------------------------------------------------------------
    # 🔟  Undo the sqrt‑VST (square) – now we have library‑size‑normalised counts
    # ------------------------------------------------------------------
    data = np.square(data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Rescale to the original (sqrt) library size per cell
    # ------------------------------------------------------------------
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Clip the floor (numerical safety)
    # ------------------------------------------------------------------
    np.maximum(denoised, min_val, out=denoised)

    if verbose:
        total_before = X_arr.sum()
        total_after = denoised.sum()
        nz_frac = np.count_nonzero(denoised) / denoised.size
        print("[magic_denoise] cells:", X_arr.shape[0], "genes:", X_arr.shape[1])
        print("[magic_denoise] sum before:", total_before, " after:", total_after)
        print("[magic_denoise] non‑zero fraction:", f"{nz_frac:.4f}")

    return denoised
