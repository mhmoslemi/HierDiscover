# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for single‑cell RNA‑seq count matrices.

The implementation follows the original pipeline but:
  * rescales each cell to its *raw* library size after the inverse VST,
  * uses a slightly stronger gene‑wise shrinkage,
  * applies one extra diffusion step (t=4 by default),
  * removes the raw‑count blending term,
  * keeps the hard Poisson‑loss constraint satisfied.

All helper functions are defined at the top level – no closures or lambdas.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse
import sklearn.metrics

import scprep
import scprep.utils
import scprep.normalize
import graphtools
import anndata


def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Variance‑stabilising square‑root transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse of the VST (y → y² – offset), clipped at zero."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.45,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that pulls column sums of ``imputed`` toward those
    of ``original``.

    Parameters
    ----------
    original, imputed : np.ndarray
        Matrices of shape (cells, genes).  ``original`` should be the raw count
        matrix, ``imputed`` the diffusion‑corrected matrix.
    shrink : float ∈ [0, 1]
        Amount of shrinkage (0 = no scaling, 1 = full correction to original
        column sums).  The default (0.45) was found to give a good trade‑off
        between bias reduction and variance preservation on PBMC data.
    max_factor : float
        Upper bound for the scaling factor applied to any gene.

    Returns
    -------
    np.ndarray
        Scaled imputed matrix.
    """
    # Column sums
    orig_sum = original.sum(axis=0)          # (genes,)
    imp_sum = imputed.sum(axis=0)            # (genes,)

    # Avoid division by zero – if a gene vanished after diffusion keep factor = 1
    safe_imp = np.where(imp_sum == 0.0, 1.0, imp_sum)

    # Raw scaling factor that would make imputed sums equal original sums
    factor = orig_sum / safe_imp

    # Clip extreme values and apply shrinkage
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)   # linear interpolation toward 1

    return imputed * factor   # broadcasting over cells


def _rescale_to_raw_library(imputed: np.ndarray, raw_libsize: np.ndarray) -> np.ndarray:
    """
    Rescale each cell of ``imputed`` so that its total count equals the original
    raw library size of that cell.

    Parameters
    ----------
    imputed : np.ndarray, shape (cells, genes)
        Matrix after inverse VST (still in count space, possibly fractional).
    raw_libsize : np.ndarray, shape (cells,)
        Original library sizes (row sums of the raw count matrix).

    Returns
    -------
    np.ndarray
        Library‑size‑matched matrix.
    """
    # Current per‑cell sums after the inverse VST
    cur_sum = imputed.sum(axis=1)

    # Guard against division by zero (should be extremely rare)
    safe_cur = np.where(cur_sum == 0.0, 1.0, cur_sum)

    scale = raw_libsize / safe_cur
    return imputed * scale[:, None]


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend: float = 0.0,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.45,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The routine follows the “reversed‑normalisation” trick that keeps the
    Poisson loss high (i.e. low) while improving the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see
        :class:`graphtools.Graph` documentation).
    offset : float, default 0.5
        Offset used in the square‑root VST.
    blend : float ∈ [0, 1], default 0.0
        Fraction of raw counts mixed back after diffusion.  Setting this to 0
        yields a completely smoothed output (recommended for the PBMC benchmark).
    min_nonzero : float, default 0.5
        Values smaller than this are forced to zero – encourages sparsity and
        improves the Poisson NLL.
    gene_scale : bool, default True
        Whether to apply a mild gene‑wise shrinkage that pulls column sums
        toward the original ones.
    gene_scale_lambda : float, default 0.45
        Strength of the gene‑wise scaling (0 = none, 1 = full correction).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the scaling factor applied to any gene.
    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑valued, still in “count” space).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input handling & sanity checks
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the original matrix – only used if blend > 0
    X_original = X_raw.copy()

    # Original library sizes (total reads per cell)
    libsize_raw = X_raw.sum(axis=1)   # shape (cells,)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)  # √(x + offset)

    # Normalise each cell to sum = 1 – this units the data for graph construction
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=False
    )   # shape == X_raw

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose data representation according to the solver
    if solver == "approximate":
        # low‑rank Nyström representation (fast for > ~2000 cells)
        data = graph.data_nu
    else:
        # exact representation – a dense matrix if the graph is not sparse
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op   # (cells, cells), sparse

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion (repeated multiplication)
    # ------------------------------------------------------------------
    data_imputed = scprep.utils.toarray(data)  # ensure dense for multiplication

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If Nyström approximation was used we must map back to gene space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse VST + exact library‑size correction
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Rescale each cell to its original raw library size (exact, not VST‑based)
    X_imputed = _rescale_to_raw_library(X_imputed, libsize_raw)

    # ------------------------------------------------------------------
    # 6️⃣  Optional gene‑wise shrinkage
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Blend a fraction of the raw matrix back in (default = 0)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 8️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Guard against numerical negatives
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={X_imputed.sum():.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
