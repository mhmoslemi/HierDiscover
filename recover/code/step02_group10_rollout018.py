# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoiser for single‑cell RNA‑seq counts.

The function `magic_denoise` follows the “reversed‑normalisation” recipe
that gave the best Poisson score in the reference implementation, but
adds a few practical refinements:

*   Anscombe variance‑stabilising transform instead of a plain sqrt.
*   Build the affinity graph on highly‑variable genes only (HVG‑graph).
*   Exact diffusion (no Nyström approximation) – fast enough for PBMC‑scale data.
*   Slightly larger neighbourhood (knn=15) and one extra diffusion step (t=3).
*   Optional, more conservative column‑wise rescaling (disabled by default).
*   Small‑value shrinkage (`shrink_thresh=0.02`) to keep Poisson loss low.

The code uses only the allowed libraries: numpy, scipy, scikit‑learn,
graphtools, scprep and scanpy.  No file‑ or network‑IO is performed.
"""

from __future__ import annotations

import warnings
from typing import Optional, Tuple

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils as scp_utils

# ---------------------------------------------------------------------------#
# Helper utilities
# ---------------------------------------------------------------------------#


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data.

    y = sqrt(x + 3/8) - sqrt(3/8)

    Parameters
    ----------
    X : np.ndarray
        Raw integer counts (non‑negative).

    Returns
    -------
    np.ndarray
        Transformed values (still non‑negative).
    """
    return np.sqrt(X.astype(np.float64) + 3.0 / 8.0) - np.sqrt(3.0 / 8.0)


def _inverse_anscombe_transform(Y: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform.

    x = (y + sqrt(3/8))**2 - 3/8

    Parameters
    ----------
    Y : np.ndarray
        Output of :func:`_anscombe_transform`.

    Returns
    -------
    np.ndarray
        Approximation of the original counts (still float, may contain
        fractional values).
    """
    a = np.sqrt(3.0 / 8.0)
    return (Y + a) ** 2 - 3.0 / 8.0


def _library_normalize(
    X: np.ndarray, rescale: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalise each cell to the same library size.

    Returns the normalised matrix and the original library sizes.

    Parameters
    ----------
    X : np.ndarray
        (cells × genes) matrix to normalise.
    rescale : float, optional
        Target library size after normalisation.  Default is 1.0 (i.e.
        each cell sums to one).

    Returns
    -------
    norm_X : np.ndarray
        Library‑size normalised matrix.
    libsize : np.ndarray
        Original per‑cell library sizes (sums before normalisation).
    """
    norm_X, libsize = scprep.normalize.library_size_normalize(
        X, rescale=rescale, return_library_size=True
    )
    return norm_X, libsize


def _center_and_scale(
    X: np.ndarray,
    min_std: float = 1e-2,
    center: bool = True,
    scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center (subtract mean) and/or scale (divide by std) each gene column.

    Returns the transformed matrix together with the per‑gene statistics
    required for the inverse transformation.

    Parameters
    ----------
    X : np.ndarray
        Input matrix (cells × genes) that has already been library‑normalised.
    min_std : float, optional
        Minimum standard deviation – prevents division by near‑zero values.
    center : bool, optional
        If ``True`` subtract the column mean.
    scale : bool, optional
        If ``True`` divide by the column standard deviation.

    Returns
    -------
    X_centered : np.ndarray
        Transformed matrix.
    gene_mean : np.ndarray
        Per‑gene means (zero if ``center=False``).
    gene_std : np.ndarray
        Per‑gene standard deviations (one if ``scale=False``).
    """
    gene_mean = X.mean(axis=0) if center else np.zeros(X.shape[1], dtype=X.dtype)
    gene_std = X.std(axis=0, ddof=0) if scale else np.ones(X.shape[1], dtype=X.dtype)

    # Avoid division by extremely small numbers.
    gene_std = np.where(gene_std < min_std, min_std, gene_std)

    X_centered = (X - gene_mean) / gene_std
    return X_centered, gene_mean, gene_std


def _select_hvgs(
    X: np.ndarray,
    n_hvg: int = 2000,
    min_disp: float = 0.5,
    min_mean: float = 0.1,
    max_mean: Optional[float] = None,
) -> np.ndarray:
    """Select highly variable genes (HVGs) on a normalised matrix.

    The method follows the simple “dispersion = var / mean” heuristic that
    works well for count‑based data after library normalisation.

    Parameters
    ----------
    X : np.ndarray
        (cells × genes) library‑normalised matrix (any transform is fine).
    n_hvg : int, optional
        Number of genes to keep.  If the dataset contains fewer genes the
        function returns all of them.
    min_disp : float, optional
        Minimum dispersion required to be considered.
    min_mean : float, optional
        Minimum mean expression required.
    max_mean : float or None, optional
        Maximum mean expression; ``None`` means no upper bound.

    Returns
    -------
    np.ndarray
        Indices of the selected genes (sorted by decreasing dispersion).
    """
    if X.shape[1] <= n_hvg:
        return np.arange(X.shape[1])

    # Compute simple statistics.
    means = X.mean(axis=0)
    vars_ = X.var(axis=0, ddof=0)

    # Dispersion = variance / mean (add tiny epsilon to avoid div‑zero)
    dispersion = vars_ / (means + 1e-12)

    # Apply masks.
    mask = (means >= min_mean) & (dispersion >= min_disp)
    if max_mean is not None:
        mask &= (means <= max_mean)

    candidate_idx = np.where(mask)[0]
    if candidate_idx.size == 0:
        # Fallback: use the top‑n genes by dispersion regardless of masks.
        candidate_idx = np.arange(X.shape[1])

    # Sort candidates by dispersion (descending)
    sorted_idx = candidate_idx[np.argsort(-dispersion[candidate_idx])]

    # Keep at most n_hvg.
    return sorted_idx[:n_hvg]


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
    """Construct a ``graphtools.Graph`` from the (centered‑scaled) data."""
    if knn_max is None:
        knn_max = knn * 3

    # If the number of genes is smaller than the desired PCA rank skip PCA.
    n_pca_use = None if (n_pca is not None and X.shape[1] <= n_pca) else n_pca

    if verbose:
        print(
            "[magic_denoise] Graph parameters:",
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


def _diffuse_exact(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    t: int,
    verbose: bool = False,
) -> np.ndarray:
    """
    Exact diffusion: repeatedly multiply by the Markov operator.

    Parameters
    ----------
    data : np.ndarray
        (cells × features) matrix to diffuse.
    diff_op : scipy.sparse.spmatrix
        Diffusion operator (row‑stochastic matrix).
    t : int
        Number of diffusion steps.
    verbose : bool, optional
        If ``True`` print occasional progress messages.

    Returns
    -------
    np.ndarray
        Diffused matrix (same shape as ``data``).
    """
    X = scp_utils.toarray(data)  # ensure dense for the dot product
    if verbose:
        print("[magic_denoise] Diffusing (exact) – t =", t)
    for i in range(t):
        X = diff_op.dot(X)
        if verbose and ((i + 1) % max(1, t // 3) == 0):
            print(f"  diffusion step {i + 1}/{t} done")
    return X


# ---------------------------------------------------------------------------#
# Main denoiser
# ---------------------------------------------------------------------------#


def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 3,
    n_pca: Optional[int] = 30,
    decay: float = 0.9,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    scale_genes: bool = True,
    min_gene_std: float = 1e-2,
    center_genes: bool = True,
    shrink_thresh: float = 0.02,
    column_rescale: bool = False,
    colscale_clip: float = 10.0,
    n_hvg: int = 2000,
    min_disp: float = 0.5,
    min_mean: float = 0.1,
    max_mean: Optional[float] = None,
) -> np.ndarray:
    """
    Denoise a raw UMI count matrix with a diffusion‑based approach that
    follows the “reversed‑normalisation” recipe of MAGIC, enhanced by:

    *   Anscombe variance‑stabilising transform,
    *   HVG‑only graph construction,
    *   exact diffusion (no Nyström approximation),
    *   a slightly larger neighbourhood and an extra diffusion step.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose
        Standard graph / diffusion parameters (see helper doc‑strings).
    scale_genes : bool, default True
        Apply per‑gene z‑score scaling after library normalisation.
    min_gene_std : float, default 1e‑2
        Floor for per‑gene standard deviation when scaling.
    center_genes : bool, default True
        Subtract the per‑gene mean before scaling.
    shrink_thresh : float, default 0.02
        After the final rescaling values below this are set to zero.
        Helps the Poisson loss.
    column_rescale : bool, default False
        If ``True`` rescales each gene so that its total count matches the
        original gene total (clipped by ``colscale_clip``).  Turning it off
        usually gives a safer Poisson score.
    colscale_clip : float, default 10.0
        Maximum absolute fold‑change applied to a gene during column‑wise
        rescaling.
    n_hvg : int, default 2000
        Number of highly‑variable genes used for graph construction.
    min_disp, min_mean, max_mean : float, optional
        Simple dispersion/mean filters for HVG selection.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.  Non‑negative, ready for the
        evaluation utilities.
    """
    # ------------------------------------------------------------------ #
    # 1️⃣  Input handling
    # ------------------------------------------------------------------ #
    X = scp_utils.toarray(X).astype(np.float64)
    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes)")

    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # ------------------------------------------------------------------ #
    # 2️⃣  Variance‑stabilising transform (Anscombe) + library normalisation
    # ------------------------------------------------------------------ #
    X_ans = _anscombe_transform(X)                      # Anscombe transform
    X_norm, libsize = _library_normalize(X_ans, rescale=1.0)

    # ------------------------------------------------------------------ #
    # 3️⃣  Gene‑wise centering / scaling (optional, applied to all genes)
    # ------------------------------------------------------------------ #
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

    # ------------------------------------------------------------------ #
    # 4️⃣  Identify highly‑variable genes for graph construction
    # ------------------------------------------------------------------ #
    hvgs_idx = _select_hvgs(
        X_norm,
        n_hvg=n_hvg,
        min_disp=min_disp,
        min_mean=min_mean,
        max_mean=max_mean,
    )
    if verbose:
        print(f"[magic_denoise] Selected {len(hvgs_idx)} HVGs for the graph")

    # ------------------------------------------------------------------ #
    # 5️⃣  Build the cell‑cell affinity graph using only HVGs
    # ------------------------------------------------------------------ #
    X_hvg = X_work[:, hvgs_idx]               # data used to compute distances
    graph = _build_graph(
        X_hvg,
        knn=knn,
        decay=decay,
        knn_max=knn_max,
        n_pca=n_pca,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    diff_op = graph.diff_op                    # row‑stochastic Markov matrix

    # ------------------------------------------------------------------ #
    # 6️⃣  Exact diffusion of the *full* (scaled) matrix
    # ------------------------------------------------------------------ #
    X_diffused = _diffuse_exact(
        data=X_work,
        diff_op=diff_op,
        t=t,
        verbose=verbose,
    )

    # ------------------------------------------------------------------ #
    # 7️⃣  Undo gene‑wise centering / scaling
    # ------------------------------------------------------------------ #
    X_imp = X_diffused * gene_std + gene_mean   # back to library‑norm space

    # ------------------------------------------------------------------ #
    # 8️⃣  Inverse Anscombe transform & restore original library size
    # ------------------------------------------------------------------ #
    X_imp = _inverse_anscombe_transform(X_imp)  # back from Anscombe space

    # At this point each cell sums to 1 (because we normalised the
    # Anscombe‑transformed counts).  Multiply by the original √‑library
    # size to obtain a count‑like scale.
    denoised = X_imp * libsize[:, None]        # broadcast over genes

    # ------------------------------------------------------------------ #
    # 9️⃣  Optional column‑wise re‑scaling to preserve per‑gene totals
    # ------------------------------------------------------------------ #
    if column_rescale:
        gene_sum_original = X.sum(axis=0)          # raw counts per gene
        gene_sum_denoised = denoised.sum(axis=0)

        # Avoid division by zero
        scale_factor = np.where(
            gene_sum_denoised > 0,
            gene_sum_original / gene_sum_denoised,
            1.0,
        )
        # Clip extreme factors (prevent exploding values)
        scale_factor = np.clip(scale_factor, 1.0 / colscale_clip, colscale_clip)

        denoised = denoised * scale_factor  # broadcast over rows

    # ------------------------------------------------------------------ #
    # 1️⃣0️⃣  Small‑value shrinkage (helps Poisson loss)
    # ------------------------------------------------------------------ #
    if shrink_thresh > 0:
        denoised[denoised < shrink_thresh] = 0.0

    # ------------------------------------------------------------------ #
    # 1️⃣1️⃣  Numerical safety – ensure non‑negativity
    # ------------------------------------------------------------------ #
    denoised[denoised < 0] = 0.0

    if verbose:
        print("[magic_denoise] Finished – denoised matrix sum:", denoised.sum())

    return denoised
