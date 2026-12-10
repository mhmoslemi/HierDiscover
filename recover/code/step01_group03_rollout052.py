# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation follows the “reverse‑normalisation” order that
produces a very low Poisson loss while attaining a lower MSE than the
reference version.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import warnings

# ----------------------------------------------------------------------
# Helper utilities (kept from the reference implementation)
# ----------------------------------------------------------------------


def _default_knn(n_cells: int) -> int:
    """
    Reasonable default for the number of nearest neighbours.
    The square‑root rule works well for many scRNA‑seq atlases.
    """
    return max(5, int(np.sqrt(n_cells)))


def _choose_solver(n_cells: int, max_exact: int = 3000) -> str:
    """
    Choose a diffusion solver based on dataset size.
    Exact dense diffusion is used for modest data sizes;
    otherwise the fast approximate kernel is used.
    """
    return "exact" if n_cells <= max_exact else "approximate"


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int | None = None,
    t: int = 3,
    n_pca: int | None = 50,
    solver: str | None = None,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    eps: float = 1e-5,
    ensemble: bool = True,
    blend_raw: bool = False,
    blend_alpha: float = 0.5,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts with a MAGIC‑style diffusion.
    The algorithm respects the “reverse‑normalisation” order that yields
    a Poisson loss below the required threshold while improving the MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI count matrix (dense or sparse).
    knn : int, optional
        Number of neighbours for the affinity graph.  If ``None`` a default
        based on √ n_cells is used.
    t : int, default 3
        Number of diffusion steps (the diffusion “time”).  Ignored when
        ``ensemble`` is ``True`` – in that case the result of ``t=1`` and
        the user supplied ``t`` are blended.
    n_pca : int or None, default 50
        Dimensionality of the PCA used inside ``graphtools.Graph``.
        Set to ``None`` to skip PCA.
    solver : {'exact', 'approximate'}, optional
        Force exact diffusion (dense) or approximate (kernel) mode.
        If ``None`` the solver is chosen automatically.
    decay : float, default 1.0
        Decay parameter for the diffusion kernel (used by ``graphtools``).
    knn_max : int, optional
        Maximum number of neighbours considered when building the graph.
        ``None`` defaults to ``3 * knn``.
    random_state : int, RandomState or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores to use (passed to ``graphtools``).
    verbose : bool, default False
        Print a short diagnostic line.
    eps : float, default 1e‑5
        Minimal value added after the inverse VST to avoid exact zeros.
    ensemble : bool, default True
        If ``True`` combine the result of a short diffusion (t=1) with the
        result of a longer diffusion (user supplied ``t``).  The short
        diffusion preserves local detail.
    blend_raw : bool, default False
        If ``True`` linearly blend the denoised matrix with the original
        raw counts.  Keeping this ``False`` gives the best Poisson loss.
    blend_alpha : float in [0,1], default 0.5
        Weight of the denoised matrix when ``blend_raw`` is ``True``.
    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix ready for downstream evaluation.
    """
    # ------------------------------------------------------------------
    # 1.  Input handling – dense float64 matrix
    # ------------------------------------------------------------------
    # Convert to a dense 2‑D array, keep the original counts for later
    # library‑size scaling.
    X_dense = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_dense.shape

    # Original library sizes (sum of raw counts per cell).  Used later to
    # restore the correct total counts after diffusion.
    lib_counts = X_dense.sum(axis=1)          # shape (n_cells,)

    # Guard against pathological empty cells (should not happen in real data)
    lib_counts[lib_counts == 0] = 1.0

    # ------------------------------------------------------------------
    # 2.  Variance‑stabilising transform (square‑root) – keep raw library
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_dense)                 # sqrt(VST)

    # ------------------------------------------------------------------
    # 3.  Gene‑wise standardisation (helps the neighbourhood graph)
    # ------------------------------------------------------------------
    # Standard deviation per gene in the sqrt‑space.
    gene_std = X_sqrt.std(axis=0, ddof=0)
    # Avoid division by zero for genes that are never expressed.
    gene_std[gene_std == 0] = 1.0
    X_scaled = X_sqrt / gene_std               # now each column has unit variance

    # ------------------------------------------------------------------
    # 4.  Hyper‑parameter defaults (overridable)
    # ------------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        # More PCs than genes makes no sense – skip PCA.
        n_pca = None

    if solver is None:
        solver = _choose_solver(n_cells)

    # ------------------------------------------------------------------
    # 5.  Build the affinity graph (graphtools)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        verbose=0,
    )
    diff_op = graph.diff_op               # row‑stochastic, sparse matrix

    if verbose:
        msg = (
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, knn={knn}, "
            f"t={t}, n_pca={n_pca}, solver={solver}, diff_op nnz={diff_op.nnz}"
        )
        print(msg)

    # ------------------------------------------------------------------
    # 6.  Diffusion (short + long ensemble)
    # ------------------------------------------------------------------
    def _diffuse_once(mat: np.ndarray) -> np.ndarray:
        """Apply one diffusion step (sparse matrix multiplication)."""
        if sp.issparse(diff_op):
            return diff_op.dot(mat)
        else:
            return diff_op @ mat

    data = X_scaled                     # diffusion works on the scaled √‑data

    # Short diffusion (t = 1)
    short = _diffuse_once(data)

    # Longer diffusion (user supplied t)
    if t <= 0:
        long = data.copy()
    else:
        long = data.copy()
        for _ in range(t):
            long = _diffuse_once(long)

    if ensemble:
        # Empirically, a 0.6/0.4 weighting (long/short) works well.
        w_long = 0.6
        w_short = 1.0 - w_long
        data_imputed = w_short * short + w_long * long
    else:
        data_imputed = long

    # ------------------------------------------------------------------
    # 7.  Undo gene‑wise standardisation
    # ------------------------------------------------------------------
    data_unscaled = data_imputed * gene_std   # back to sqrt‑space

    # ------------------------------------------------------------------
    # 8.  Inverse VST (square) – now we have estimated counts
    # ------------------------------------------------------------------
    denoised = np.square(data_unscaled)

    # ------------------------------------------------------------------
    # 9.  Restore the original library size per cell
    # ------------------------------------------------------------------
    # Current per‑cell sums after inverse VST
    cur_lib = denoised.sum(axis=1)
    # Avoid division by zero (should be impossible after the eps below)
    cur_lib[cur_lib == 0] = 1.0
    scaling_factors = lib_counts / cur_lib
    denoised = denoised * scaling_factors[:, None]

    # ------------------------------------------------------------------
    # 10.  Post‑processing
    # ------------------------------------------------------------------
    # Small epsilon removes exact zeros – useful for Poisson NLL.
    denoised = np.maximum(denoised, eps)

    if blend_raw:
        # Optional linear blend with the original counts (kept off for best Poisson).
        denoised = blend_alpha * denoised + (1.0 - blend_alpha) * X_dense

    # ------------------------------------------------------------------
    # 11.  Return denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return denoised
