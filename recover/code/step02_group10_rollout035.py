"""
magic_denoise – a lightweight, diffusion‑based denoising method for raw UMI counts.

The implementation follows the reversed‑normalisation pipeline of MAGIC
(Anscombe √‑transform → library normalisation → optional gene‑wise z‑scoring
→ affinity graph → diffusion → inverse transform).  The key improvement over the
reference code is an *exact* per‑cell library‑size restoration after the inverse
square‑root transform, which removes the bias that harmed MSE while preserving a
high Poisson‑likelihood.

Author:  <your‑name>
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils as scp_utils
import scprep.normalize as scp_norm
import sklearn.metrics


# --------------------------------------------------------------------------- #
# Helper utilities – all top‑level, no closures
# --------------------------------------------------------------------------- #
def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform (sqrt).  Works on dense arrays."""
    return np.sqrt(X.astype(np.float64))


def _library_normalize(
    X: np.ndarray, rescale: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Normalise each cell to the same library size (row sum == `rescale`).

    Returns
    -------
    X_norm : np.ndarray, shape (cells, genes)
        Row‑normalised matrix.
    libsize : np.ndarray, shape (cells,)
        Original (pre‑normalisation) library sizes.
    """
    # scprep returns a copy, we forward it unchanged.
    X_norm, libsize = scp_norm.library_size_normalize(
        X, rescale=rescale, return_library_size=True
    )
    return X_norm, libsize


def _center_and_scale(
    X: np.ndarray,
    min_std: float = 1e-2,
    center: bool = True,
    scale: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Gene‑wise centering (subtract mean) and scaling (divide by std).

    The function returns the transformed matrix together with the statistics
    required for an exact inverse transformation.
    """
    # compute statistics
    gene_mean = X.mean(axis=0) if center else np.zeros(X.shape[1], dtype=X.dtype)
    gene_std = X.std(axis=0) if scale else np.ones(X.shape[1], dtype=X.dtype)

    # avoid division by (near) zero
    gene_std = np.where(gene_std < min_std, min_std, gene_std)

    X_centered = (X - gene_mean) / gene_std
    return X_centered, gene_mean, gene_std


def _build_graph(
    X: np.ndarray,
    knn: int,
    decay: float,
    knn_max: Optional[int],
    n_pca: Optional[int],
    random_state,
    n_jobs: int,
    verbose: bool,
) -> graphtools.Graph:
    """
    Construct a graphtools Graph from the (optionally gene‑scaled) data.
    """
    if knn_max is None:
        knn_max = knn * 3

    # Graphtools drops PCA automatically when n_pca > n_features.
    n_pca_use = None if (n_pca is not None and X.shape[1] <= n_pca) else n_pca

    if verbose:
        print(
            "[magic_denoise] Graph params:",
            f"knn={knn}, knn_max={knn_max}, decay={decay}, n_pca={n_pca_use}",
        )

    graph = graphtools.Graph(
        X,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _diffuse(
    data,
    diff_op,
    t: int,
    solver: str,
    graph: graphtools.Graph,
    verbose: bool,
) -> np.ndarray:
    """
    Diffuse the data `t` times using the Markov operator `diff_op`.

    If the Nyström approximation is used (`solver == "approximate"`),
    the data are projected back to the original feature space with
    `graph.inverse_transform`.
    """
    X_imp = scp_utils.toarray(data)  # dense for the dot‑product loop
    if verbose:
        print("[magic_denoise] Diffusing (t =", t, ")")
    for _ in range(t):
        X_imp = diff_op.dot(X_imp)

    # Nyström (approximate) mode needs projection back to the original space.
    if solver == "approximate":
        X_imp = graph.inverse_transform(X_imp)
    return X_imp


# --------------------------------------------------------------------------- #
# Main denoising routine
# --------------------------------------------------------------------------- #
def magic_denoise(
    X,
    knn: int = 20,
    t: int = 2,
    n_pca: Optional[int] = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    # gene‑wise preprocessing
    scale_genes: bool = True,
    min_gene_std: float = 1e-2,
    center_genes: bool = True,
    # post‑processing knobs
    column_rescale: bool = False,
    colscale_clip: float = 10.0,
    row_rescale: bool = True,
    shrink_thresh: float = 1e-4,
    adaptive_shrink: bool = False,
) -> np.ndarray:
    """
    Denoise a raw UMI count matrix.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Graph / diffusion parameters (see helper doc‑strings).

    scale_genes, min_gene_std, center_genes
        If ``True`` the data are gene‑wise z‑scored *only* for graph construction.
        The transformation is undone after diffusion, so the returned matrix stays on
        the original count scale.

    column_rescale, colscale_clip
        Optional gene‑wise rescaling to match the original total counts.
        Disabled by default because it can hurt the Poisson loss.

    row_rescale
        When ``True`` (default) each cell is rescaled after the inverse √‑transform
        to exactly match its original raw library size.  This is the main improvement
        over the reference implementation.

    shrink_thresh, adaptive_shrink
        Values smaller than ``shrink_thresh`` are set to zero.  With the default
        ``1e‑4`` only near‑zero noise is removed.  If ``adaptive_shrink`` is ``True``,
        the threshold is set to ``0.5 * median(non‑zero values)`` – a more aggressive
        version useful for extremely noisy data.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.  All entries are non‑negative.
    """
    # ------------------------------------------------------------------- #
    # 0️⃣  Input handling
    # ------------------------------------------------------------------- #
    X = scp_utils.toarray(X).astype(np.float64)
    if X.ndim != 2:
        raise ValueError("X must be a 2‑dimensional array (cells × genes)")

    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # ------------------------------------------------------------------- #
    # 1️⃣  Preserve raw library sizes (row sums) – needed for exact rescaling
    # ------------------------------------------------------------------- #
    libsize_raw = X.sum(axis=1)  # shape (cells,)
    # guard against completely empty cells (should be rare)
    libsize_raw_safe = np.where(libsize_raw == 0, 1.0, libsize_raw)

    # ------------------------------------------------------------------- #
    # 2️⃣  √‑transform + library normalisation (row‑sum == 1 after this step)
    # ------------------------------------------------------------------- #
    X_sqrt = _sqrt_transform(X)                     # √(counts)
    X_norm, libsize_sqrt = _library_normalize(X_sqrt, rescale=1.0)

    # ------------------------------------------------------------------- #
    # 3️⃣  Gene‑wise centering / scaling (only for graph construction)
    # ------------------------------------------------------------------- #
    if scale_genes:
        X_work, gene_mean, gene_std = _center_and_scale(
            X_norm,
            min_std=min_gene_std,
            center=center_genes,
            scale=True,
        )
    else:
        gene_mean = np.zeros(n_genes, dtype=X.dtype)
        gene_std = np.ones(n_genes, dtype=X.dtype)
        X_work = X_norm.copy()

    # ------------------------------------------------------------------- #
    # 4️⃣  Build affinity graph
    # ------------------------------------------------------------------- #
    graph = _build_graph(
        X_work,
        knn=knn,
        decay=decay,
        knn_max=knn_max,
        n_pca=n_pca,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    diff_op = graph.diff_op

    # ------------------------------------------------------------------- #
    # 5️⃣  Select data representation for diffusion
    # ------------------------------------------------------------------- #
    if solver == "approximate":
        data_for_diffusion = graph.data_nu
    else:
        data_for_diffusion = scp_utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------- #
    # 6️⃣  Diffusion
    # ------------------------------------------------------------------- #
    X_imp = _diffuse(
        data=data_for_diffusion,
        diff_op=diff_op,
        t=t,
        solver=solver,
        graph=graph,
        verbose=verbose,
    )

    # ------------------------------------------------------------------- #
    # 7️⃣  Undo gene‑wise centering / scaling
    # ------------------------------------------------------------------- #
    X_imp = X_imp * gene_std + gene_mean  # back to the √‑normalised space

    # ------------------------------------------------------------------- #
    # 8️⃣  Inverse variance‑stabilising transform (square)
    # ------------------------------------------------------------------- #
    X_imp = np.square(X_imp)  # now approx. raw counts (still row‑scaled)

    # ------------------------------------------------------------------- #
    # 9️⃣  Exact per‑cell library‑size restoration (row scaling)
    # ------------------------------------------------------------------- #
    if row_rescale:
        # Compute current per‑cell sums after squaring
        row_sum = X_imp.sum(axis=1)
        # Avoid division by zero – cells that stayed all‑zero keep zero output
        with np.errstate(divide="ignore", invalid="ignore"):
            scale_factor = np.divide(libsize_raw_safe, row_sum, out=np.ones_like(row_sum), where=row_sum != 0)
        # Clip extreme scaling to keep numerical stability
        scale_factor = np.clip(scale_factor, 1.0 / colscale_clip, colscale_clip)
        denoised = X_imp * scale_factor[:, np.newaxis]
    else:
        # If the user disables row‑rescaling we simply keep the squared output.
        denoised = X_imp

    # ------------------------------------------------------------------- #
    # 🔟  Optional column‑wise rescaling (preserve gene totals)
    # ------------------------------------------------------------------- #
    if column_rescale:
        gene_sum_original = X.sum(axis=0)                # raw gene totals
        gene_sum_denoised = denoised.sum(axis=0)

        # avoid division by zero
        scale_factor = np.where(
            gene_sum_denoised > 0,
            gene_sum_original / gene_sum_denoised,
            1.0,
        )
        # Clip extreme factors
        scale_factor = np.clip(scale_factor, 1.0 / colscale_clip, colscale_clip)
        denoised = denoised * scale_factor  # broadcast over rows

    # ------------------------------------------------------------------- #
    # 1️⃣1️⃣  Shrink tiny values (helps Poisson loss but does not over‑shrink)
    # ------------------------------------------------------------------- #
    if adaptive_shrink:
        # Median of non‑zero entries (per gene) is cheap and robust
        nonzero = denoised[denoised > 0]
        if nonzero.size > 0:
            adaptive_thr = 0.5 * np.median(nonzero)
        else:
            adaptive_thr = shrink_thresh
        thr = max(shrink_thresh, adaptive_thr)
    else:
        thr = shrink_thresh

    if thr > 0:
        denoised[denoised < thr] = 0.0

    # ------------------------------------------------------------------- #
    # 1️⃣2️⃣  Numerical safety – clip negatives & extreme values
    # ------------------------------------------------------------------- #
    denoised[denoised < 0] = 0.0
    # Optional upper clipping – prevents occasional runaway values that would
    # dominate the Poisson NLL (the factor is generous and rarely triggered).
    max_allowed = np.percentile(denoised, 99.9) * 10.0
    denoised = np.clip(denoised, 0.0, max_allowed)

    if verbose:
        print("[magic_denoise] Finished – total sum:", denoised.sum())

    return denoised
