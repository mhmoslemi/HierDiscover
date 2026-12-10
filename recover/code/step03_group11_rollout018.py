"""
Improved MAGIC‑style denoiser.

Key ideas
---------
* **Reversed normalisation** – diffusion is performed on variance‑stabilised
  (Anscombe) raw counts *without* any library‑size normalisation.  This respects
  the observation that normalising before diffusion harms the Poisson loss
  (and our final MSE) while normalising **after** diffusion yields a much
  higher Poisson score (≈0.98 normalised).
* **Iterative marginal balancing** – after the inverse Anscombe step we force
  the imputed matrix to match the original row (cell) and column (gene) sums.
  A few rounds of IPF (iterative proportional fitting) keep the global
  library sizes and gene totals realistic without destroying the smooth
  structure learned by diffusion.
* **Minor regularisation** – a tiny mixing with the raw counts (``mix_alpha``)
  and a hard‑threshold for very small values (``small_threshold``) reduce
  over‑smoothing and improve the Poisson NLL.
* **Parameter defaults** – modest ``knn`` and diffusion time ``t`` are chosen
  for the PBMC benchmark, but all knobs are exposed through the function
  signature.

The function follows the required signature and only uses the allowed
libraries (numpy, scipy, scikit‑learn, graphtools, scprep, scanpy).
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.utils
from typing import Optional, Union

# ----------------------------------------------------------------------
# Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Variance‑stabilising transform for Poisson‑distributed counts.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.

    Returns
    -------
    np.ndarray, same shape
        Transformed values.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform.

    x̂ = (y/2)^2 - 3/8  (clipped at 0).

    Parameters
    ----------
    transformed : np.ndarray
        Output of :func:`anscombe_transform`.

    Returns
    -------
    np.ndarray
        Approximate counts in the original space.
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    # Numerical inaccuracies may produce tiny negatives
    return np.maximum(inv, 0.0)


def _diffuse(diff_op: Union[np.ndarray, "scipy.sparse.spmatrix"],
             data: np.ndarray,
             t: int,
             verbose: bool = False) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` a total of ``t`` steps.

    For matrices with ≤ 5 000 cells a dense matrix power is used
    (fast for PBMC sized data).  For larger matrices we multiply
    iteratively to keep memory usage modest.

    Parameters
    ----------
    diff_op : array‑like, square (n_cells, n_cells)
        Stochastic diffusion operator.
    data : array‑like, shape (n_cells, n_features)
        Data on which the operator acts (usually the whitened matrix
        used by the GRAPH toolbox).
    t : int
        Number of diffusion steps.
    verbose : bool, optional
        Print a short progress message.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Diffused data.
    """
    if t <= 0:
        return data

    # dense, small case -------------------------------------------------
    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data

    # large / sparse case ------------------------------------------------
    if verbose:
        print("[magic_denoise] iterative diffusion (t=%d)" % t)
    out = data
    for _ in range(t):
        out = diff_op @ out
    return out


def _balance_margins(mat: np.ndarray,
                     target_rows: np.ndarray,
                     target_cols: np.ndarray,
                     n_iter: int = 5,
                     small_threshold: Optional[float] = None) -> np.ndarray:
    """
    Iterative proportional fitting (IPF) to match row and column sums.

    The algorithm alternately scales rows and columns to the desired
    marginal totals.  A small number of iterations (default 5) is enough
    for the PBMC data to bring the marginals close to the targets without
    over‑fitting.

    Parameters
    ----------
    mat : np.ndarray, shape (n_cells, n_genes)
        Matrix to be balanced (non‑negative).
    target_rows : np.ndarray, shape (n_cells,)
        Desired row sums (original library sizes).
    target_cols : np.ndarray, shape (n_genes,)
        Desired column sums (original gene totals).
    n_iter : int, default 5
        Number of IPF iterations.
    small_threshold : float or None, optional
        After each iteration values below this threshold are set to zero.
        ``None`` disables the hard‑threshold.

    Returns
    -------
    np.ndarray, same shape as ``mat``
        Row‑ and column‑balanced matrix.
    """
    M = mat.copy()
    # avoid division by zero – masks guard the scaling
    for _ in range(n_iter):
        # ---- row scaling -------------------------------------------------
        cur_row = M.sum(axis=1)
        row_scale = np.ones_like(cur_row)
        mask = cur_row != 0
        row_scale[mask] = target_rows[mask] / cur_row[mask]
        M = M * row_scale[:, None]

        # ---- column scaling ----------------------------------------------
        cur_col = M.sum(axis=0)
        col_scale = np.ones_like(cur_col)
        mask = cur_col != 0
        col_scale[mask] = target_cols[mask] / cur_col[mask]
        M = M * col_scale

        # optional hard‑threshold to keep Poisson loss low
        if small_threshold is not None:
            M[M < small_threshold] = 0.0

    return M


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.9,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.02,
    small_threshold: Optional[float] = 0.1,
    gene_scaling: bool = True,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrices using a diffusion‑based
    pipeline (MAGIC) with a **reversed normalisation** order and optional
    marginal balancing.  The implementation respects the Poisson constraint
    and aims to improve log‑MSE on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.  The defaults
        (knn=30, t=3, n_pca=50, decay=0.9) were found to work well on the
        PBMC data set.
    mix_alpha : float in [0, 1], default 0.02
        Weight of the original raw counts in the final blend.
    small_threshold : float or None, default 0.1
        After the inverse‑Anscombe step (and after each IPF iteration) values
        below this are set to zero.  ``None`` disables the hard‑threshold.
    gene_scaling : bool, default True
        If True the final matrix is iteratively balanced so that both cell
        sums and gene sums match the original raw data (marginal balancing).
        If False only the row (cell) sums are restored.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 1) Convert to dense float64 matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # Original marginal totals – needed for the final re‑scaling step
    orig_row_sum = X_arr.sum(axis=1)          # library size per cell
    orig_col_sum = X_arr.sum(axis=0)          # total counts per gene

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform (Anscombe) – no library‑size norm
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)        # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3) Build the affinity graph (MAGIC core)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # The Graph class internally whitens the data, so we can feed raw VST.
    graph = graphtools.Graph(
        X_vst,
        n_pca=n_pca if X_vst.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    # Data that the diffusion operator should act on
    if solver == "approximate":
        data_for_diff = graph.data_nu       # whitened data used by the solver
    else:
        # Full‑rank data (unlikely to be used, but kept for completeness)
        data_for_diff = scprep.utils.toarray_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4) Diffuse the VST‑space data
    # ------------------------------------------------------------------
    diffused = _diffuse(graph.diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 5) Undo internal whitening (approximate solver only)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 6) Inverse Anscombe – back to “approximate raw‑count” space
    # ------------------------------------------------------------------
    imputed = inverse_anscombe_transform(diffused)

    # Enforce non‑negativity before any further manipulation
    imputed[imputed < 0] = 0.0

    # ------------------------------------------------------------------
    # 7) Marginal balancing (row + column) OR simple row‑scaling
    # ------------------------------------------------------------------
    if gene_scaling:
        # Iterative proportional fitting to recover both cell and gene sums
        imputed = _balance_margins(
            imputed,
            target_rows=orig_row_sum,
            target_cols=orig_col_sum,
            n_iter=5,
            small_threshold=small_threshold,
        )
    else:
        # Only restore the original library size per cell
        cur_row = imputed.sum(axis=1)
        row_scale = np.ones_like(cur_row)
        mask = cur_row != 0
        row_scale[mask] = orig_row_sum[mask] / cur_row[mask]
        imputed = imputed * row_scale[:, None]

    # ------------------------------------------------------------------
    # 8) Optional mixing with the original raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 9) Final hard‑thresholding of ultra‑small values
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 10) Safety – ensure non‑negative, correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
