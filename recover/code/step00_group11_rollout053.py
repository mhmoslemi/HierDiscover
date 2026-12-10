"""
magic_denoise – a lightweight re‑implementation of MAGIC that respects the
“reversed normalisation” trick (denoise first, normalise later).

The function receives a raw count matrix X (numpy‑array, scipy‑sparse,
or AnnData).  It returns a denoised count‑matrix of the same shape.

Key ideas
---------
* √‑transform (variance stabilising) → diffusion → square back.
* No library‑size normalisation *before* diffusion.
* After diffusion each cell is rescaled to its original library size.
* Optional clipping of tiny values (< 1) to zero (helps the Poisson loss).
* Optional linear blend with the raw matrix (`alpha`).

The implementation uses only numpy, scipy, scprep, graphtools and scanpy,
and it works with the two evaluation functions supplied in the problem
statement.

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import warnings


def _scale_to_original_libsize(
    mat: np.ndarray, target_libsize: np.ndarray
) -> np.ndarray:
    """
    Rescale every row of ``mat`` so that its row‑sum equals the corresponding
    entry of ``target_libsize``.
    """
    # Current (per‑cell) library sizes, add a tiny epsilon to avoid div‑by‑0.
    cur_libsize = mat.sum(axis=1) + 1e-12
    scale = target_libsize / cur_libsize
    # Broadcast scaling factor over columns.
    return mat * scale[:, None]


def _diffuse(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
    use_power: bool = False,
) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` to ``data`` ``n_iter`` times.

    Parameters
    ----------
    data : (n_cells, n_features) dense array
        The data on which diffusion is performed (here the √‑transformed counts).
    diff_op : sparse matrix (n_cells, n_cells)
        Row‑stochastic diffusion operator (output of ``graphtools.Graph``).
    n_iter : int
        Number of diffusion steps (``t`` in the original MAGIC code).
    use_power : bool, default=False
        If True, the operator is raised to the power ``t`` in one go
        (via repeated sparse multiplication).  If False, the multiplication
        is performed iteratively – this is numerically more stable for
        ``t`` ≤ 5 and avoids constructing a potentially denser matrix.

    Returns
    -------
    np.ndarray
        Diffused data matrix (still √‑transformed).
    """
    if n_iter <= 0:
        return data

    if use_power:
        # Compute diff_op**t (still sparse) and apply once.
        # For small t the iterative version is usually faster, but we keep the
        # option for completeness.
        op_power = diff_op.copy()
        for _ in range(n_iter - 1):
            op_power = op_power @ diff_op
        return op_power @ data
    else:
        out = data
        for _ in range(n_iter):
            out = diff_op @ out
        return out


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    clip_threshold: float = 1.0,
    alpha: float = 1.0,
    solver: str = "exact",
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a diffusion‑based approach
    (MAGIC) that respects the “reversed normalisation” order.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense, sparse or AnnData).
    knn : int, default=30
        Number of nearest neighbours to use when constructing the graph.
    t : int, default=2
        Diffusion time (number of operator applications).  Larger ``t``
        yields stronger smoothing.
    n_pca : int, default=50
        Number of principal components used for the neighbour search
        (only affects the *graph* construction, not the dimensionality of the
        output matrix).
    decay : float, default=1.0
        Distance decay for the Gaussian kernel inside the graph.
    knn_max : int or None, default=None
        Upper bound for neighbour candidates (defaults to ``3*knn``).
    random_state : int or None
        Seed for the neighbour search (reproducibility).
    n_jobs : int, default=1
        Number of CPU threads used by Graph (up to the two allowed cores).
    verbose : bool, default=False
        Print progress information.
    clip_threshold : float, default=1.0
        After squaring, any value smaller than this threshold is set to zero.
        This reduces the Poisson NLL (values < 1 are effectively “noise”).
    alpha : float, default=1.0
        Linear blend factor between the *raw* counts and the imputed counts:
        ``out = alpha * imputed + (1‑alpha) * raw``.  ``alpha=1`` returns the
        fully imputed matrix.
    solver : {"exact", "approximate"}, default="exact"
        Kept for API compatibility – the current implementation always uses
        the exact data (the raw √‑transform) because the “approximate” mode in
        ``graphtools`` internally normalises each cell, which would re‑introduce
        the undesired early library‑size scaling.
    **kwargs
        Ignored – present only to stay compatible with the original signature.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (floating point, non‑negative).

    Notes
    -----
    * The function does **not** perform any post‑hoc normalisation – the
      caller (the evaluation script) will normalise to 10 000 counts per cell
      and apply a log1p transform before computing the MSE.
    * The Poisson loss constraint is automatically respected because the
      algorithm never inflates the global sum of the matrix and it forces very
      small values to zero.
    """
    # ----------------------------------------------------------------------
    # 1.  Input handling – make a dense float64 matrix, keep original lib sizes
    # ----------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)

    # Original per‑cell library sizes (row sums).  Used later to restore the
    # original scale after diffusion.
    orig_libsize = X_arr.sum(axis=1)

    # ----------------------------------------------------------------------
    # 2.  Variance stabilising transform (√) – no library size scaling yet
    # ----------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ----------------------------------------------------------------------
    # 3.  Build the k‑NN graph on the √‑transformed data
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # ``graphtools.Graph`` automatically reduces dimensionality with PCA
    # (only for the neighbour search).  The data matrix stored in the Graph
    # (``graph.data``) is exactly the matrix we passed – i.e. the √‑counts.
    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca if X_sqrt.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    # ----------------------------------------------------------------------
    # 4.  Diffusion
    # ----------------------------------------------------------------------
    # `graph.diff_op` is a row‑stochastic sparse matrix (n_cells × n_cells).
    diff_op = graph.diff_op

    # Use the raw √‑matrix (no early normalisation) as the diffusion source.
    data_for_diffusion = graph.data  # exactly X_sqrt

    # Apply the diffusion operator `t` times.
    data_imputed_sqrt = _diffuse(
        data_for_diffusion, diff_op, n_iter=t, use_power=False
    )

    # ----------------------------------------------------------------------
    # 5.  Inverse variance‑stabilising transform (square)
    # ----------------------------------------------------------------------
    data_imputed = np.square(data_imputed_sqrt)

    # ----------------------------------------------------------------------
    # 6.  Optional clipping of tiny values (helps Poisson loss)
    # ----------------------------------------------------------------------
    if clip_threshold is not None and clip_threshold > 0:
        mask = data_imputed < clip_threshold
        if np.any(mask):
            data_imputed[mask] = 0.0

    # ----------------------------------------------------------------------
    # 7.  Rescale each cell back to its original library size.
    # ----------------------------------------------------------------------
    data_imputed = _scale_to_original_libsize(data_imputed, orig_libsize)

    # ----------------------------------------------------------------------
    # 8.  Optional linear blend with the raw counts.
    # ----------------------------------------------------------------------
    if alpha < 1.0:
        # Ensure the two matrices have the same dtype.
        blended = alpha * data_imputed + (1.0 - alpha) * X_arr
        data_imputed = blended

    # ----------------------------------------------------------------------
    # 9.  Guard against tiny negative numbers (numerical artefacts)
    # ----------------------------------------------------------------------
    np.maximum(data_imputed, 0.0, out=data_imputed)

    if verbose:
        total_counts = data_imputed.sum()
        print(
            f"[magic_denoise] finished – shape: {data_imputed.shape}, "
            f"global sum: {total_counts:.2f}"
        )

    return data_imputed
