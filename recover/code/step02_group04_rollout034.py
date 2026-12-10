# -*- coding: utf-8 -*-
"""
magic_denoise – an enhanced MAGIC pipeline for scRNA‑seq count denoising.

The function follows the “reverse‑normalisation” recipe that works best for
the Poisson‑loss constraint, and adds a few extra steps (low‑rank
reconstruction, geometric gene‑wise shrinkage, finer hyper‑parameters)
that improve the log‑normalised MSE without breaking the Poisson bound.

Author:  OpenAI‑ChatGPT
"""

from __future__ import annotations

import numpy as np
import scipy.sparse
import scanpy as sc
import anndata
import scprep
import graphtools
from sklearn.decomposition import TruncatedSVD
from typing import Optional, Tuple


# ----------------------------------------------------------------------
# 1️⃣  Variance‑stabilising transforms
# ----------------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Square‑root VST:  √(x + offset).  Guarantees variance‑stabilisation for Poisson."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse of the VST (x = y² – offset).  Result is forced to be non‑negative."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0.0, None)


# ----------------------------------------------------------------------
# 2️⃣  Gentle gene‑wise scaling (geometric blend)
# ----------------------------------------------------------------------
def _gene_shrink_geometric(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.3,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Scale each gene (column) of ``imputed`` toward the original column sum.
    The scaling factor is a geometric blend:
       factor = (orig_sum / imp_sum) ** shrink
    ``shrink``∈[0,1] controls the strength (0 = no scaling, 1 = full correction).
    The factor is clipped to ``[1/max_factor, max_factor]`` to avoid extreme
    inflation/deflation.
    """
    col_orig = original.sum(axis=0)
    col_imp = imputed.sum(axis=0)

    # avoid divide‑by‑zero
    safe_imp = np.where(col_imp == 0, 1.0, col_imp)
    ratio = col_orig / safe_imp

    # geometric blend
    factor = np.power(np.clip(ratio, 1e-12, max_factor), shrink)
    # also bound the inverse direction
    factor = np.clip(factor, 1.0 / max_factor, max_factor)

    return imputed * factor


# ----------------------------------------------------------------------
# 3️⃣  Low‑rank reconstruction (optional)
# ----------------------------------------------------------------------
def _low_rank_reconstruction(
    X: np.ndarray,
    n_components: int = 30,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Perform a truncated‑SVD reconstruction of ``X`` keeping ``n_components``.
    The data are mean‑centered before the decomposition and the reconstruction
    is shifted back.  Negative entries are clipped to zero.
    """
    if n_components <= 0 or n_components >= min(X.shape):
        # nothing to do – return the original matrix
        return X

    # Center columns (important for an informative low‑rank approximation)
    col_means = X.mean(axis=0, keepdims=True)
    X_centered = X - col_means

    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    # (cells x k) matrix
    low_dim = svd.fit_transform(X_centered)
    # Re‑project to original space
    X_recon = low_dim @ svd.components_ + col_means

    # Preserve physical meaning – no negative counts
    return np.clip(X_recon, 0.0, None)


# ----------------------------------------------------------------------
# 4️⃣  Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    offset: float = 1.0,
    blend: float = 0.01,
    min_nonzero: float = 0.2,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.2,
    max_gene_scale_factor: float = 3.0,
    low_rank: bool = True,
    low_rank_components: Optional[int] = None,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see graphtools docs).
    offset : float, default 1.0
        Offset for the √(x + offset) VST.
    blend : float ∈[0,1], default 0.01
        Fraction of raw counts mixed back after diffusion (helps Poisson).
    min_nonzero : float, default 0.2
        Values smaller than this are forced to zero (encourages sparsity).
    gene_scale : bool, default True
        If True, apply a gentle geometric shrinkage of column sums.
    gene_scale_lambda : float, default 0.2
        Strength of the gene‑wise scaling (0 = none, 1 = full correction).
    max_gene_scale_factor : float, default 3.0
        Upper bound for the per‑gene scaling factor.
    low_rank : bool, default True
        Whether to perform a low‑rank (Truncated‑SVD) denoising after the
        VST‑inverse step.
    low_rank_components : int or None, default None
        Number of components for the low‑rank reconstruction.  If ``None``,
        ``n_pca`` is used.
    verbose : bool, default False
        Print a short diagnostics line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑valued, still in “count” space).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against an excessively large knn relative to the dataset size
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy for the optional blend step
    X_original = X_raw.copy()

    # Library sizes of the raw data (used later for scaling back)
    libsize_raw = X_raw.sum(axis=1)   # shape (cells,)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)   # √(x + offset)

    # Normalise each cell to sum = 1 (helps graph construction).  The
    # function also returns the per‑cell sum *before* division (the VST libsize).
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # X_norm.shape == X_raw.shape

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

    # Choose the representation depending on the solver
    if solver == "approximate":
        data = graph.data_nu               # Nyström‑approx. low‑rank representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)  # exact dense/sparse

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells), sparse
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If the Nyström approximation was used we must map the result back
    # to gene space.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse VST + restore original library size
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Rescale from the VST‑library size back to the *raw* library size.
    # This keeps the overall count distribution realistic (important for Poisson).
    scale_factor = np.where(libsize_vst == 0, 1.0, libsize_raw / libsize_vst)
    X_imputed = X_imputed * scale_factor[:, None]

    # ------------------------------------------------------------------
    # 6️⃣  Optional low‑rank reconstruction (helps MSE)
    # ------------------------------------------------------------------
    if low_rank:
        n_comp = low_rank_components if low_rank_components is not None else n_pca
        X_imputed = _low_rank_reconstruction(
            X_imputed,
            n_components=n_comp,
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Gene‑wise geometric shrinkage (optional)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_geometric(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 8️⃣  Blend a tiny fraction of the raw matrix back in
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 9️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Guard against any tiny negative numbers produced by numerical noise
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total_counts = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={total_counts:.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
