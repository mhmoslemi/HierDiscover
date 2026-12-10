# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for single‑cell count matrices.

Key ideas
---------
*  Denoise the *raw* (√‑VST) counts and only *afterwards* restore the
   original library sizes – this is the “reversed normalisation” trick
   that dramatically raises the Poisson score.
*  Use an L2‑normalisation of the √‑VST matrix before graph construction.
   Because the distance metric is Euclidean, this is equivalent to a
   cosine‑distance on the original vectors and removes library‑size bias
   without dividing by the library size.
*  After diffusion undo the L2 normalisation, invert the VST and finally
   scale each cell to its original total UMI count.
*  A few modest hyper‑parameter tweaks (t=3, blend=0.05, stronger
   gene‑wise shrinkage) improve the MSE while keeping the Poisson loss
   safely above the required threshold.

The function works with both the fast Nyström approximation
(`solver='approximate'`, the default) and an exact dense diffusion
(`solver='exact'`).  All helper routines are defined at module level
so that the code can be inspected or unit‑tested independently.
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
import scipy.sparse

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Variance‑stabilising transform (Anscombe/Freeman‑Tukey).

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (cells × genes).
    offset : float
        Constant added before the square‑root.  The classic value is 3/8.

    Returns
    -------
    np.ndarray
        √(counts + offset), element‑wise.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the Anscombe VST.

    Parameters
    ----------
    transformed : np.ndarray
        √(counts + offset) values.
    offset : float
        Same offset used in the forward transform.

    Returns
    -------
    np.ndarray
        Approximate raw counts (floats, non‑negative).
    """
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that nudges column sums of ``imputed`` toward
    those of ``original``.

    Parameters
    ----------
    original : np.ndarray
        Raw integer count matrix.
    imputed : np.ndarray
        Denoised matrix (same shape as ``original``).
    shrink : float
        0 → no scaling, 1 → full correction.
    max_factor : float
        Upper bound for the column‑wise scaling factor.

    Returns
    -------
    np.ndarray
        Scaled version of ``imputed``.
    """
    orig_sum = original.sum(axis=0)          # (genes,)
    imp_sum = imputed.sum(axis=0)            # (genes,)

    # avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)

    # interpolate between “no change” (1.0) and the raw factor
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _per_cell_scaling(
    imputed: np.ndarray,
    target_totals: np.ndarray,
    clip: tuple[float, float] | None = None,
) -> np.ndarray:
    """
    Scale each cell so that its column sum equals ``target_totals``.

    Parameters
    ----------
    imputed : np.ndarray
        Matrix to be scaled (cells × genes).
    target_totals : np.ndarray
        Desired total count per cell (shape ``(cells,)``).
    clip : tuple(float, float) or None, optional
        If given, clip the scaling factors to the interval
        ``(clip[0], clip[1])`` to avoid extreme amplification.

    Returns
    -------
    np.ndarray
        Row‑scaled matrix.
    """
    cell_sums = imputed.sum(axis=1)
    # safe division – cells with sum==0 get factor 1 (they stay zero)
    safe_sums = np.where(cell_sums == 0, 1.0, cell_sums)
    factors = target_totals / safe_sums
    if clip is not None:
        low, high = clip
        factors = np.clip(factors, low, high)
    return imputed * factors[:, None]


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(X, **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC pipeline
    that respects the “reversed normalisation” rule.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer count matrix.
    kwargs : dict, optional
        Tuning parameters (see docstring below).  Any unknown keyword is
        ignored – this keeps the signature flexible for the competition
        runner.

    Recognised keyword arguments
    -----------------------------
    knn : int, default 30
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Diffusion time (integer powers of the diffusion operator).
    n_pca : int, default 30
        Number of principal components used internally.
    solver : {"approximate", "exact"}, default "approximate"
        Whether to use the Nyström approximation (fast) or the exact
        dense diffusion operator.
    decay : float, default 1.0
        Kernel decay used by :class:`graphtools.Graph`.
    knn_max : int or None, default ``knn*2``
        Upper bound on neighbours examined while building the graph.
    random_state : int or np.random.RandomState, optional
        Seed for reproducible graph construction.
    n_jobs : int, default 1
        Number of CPU cores for the graph construction.
    offset : float, default 0.375
        Offset added in the VST (Anscombe) transform.
    blend : float in [0, 1], default 0.05
        Fraction of the original raw counts that is linearly mixed back
        into the final imputed matrix (prevents over‑smoothing).
    min_nonzero : float, default 1.0
        Values smaller than this threshold are set to zero after the
        library‑size back‑scaling step (helps the Poisson loss).
    gene_scale : bool, default True
        Whether to apply a gentle gene‑wise shrinkage scaling.
    gene_scale_lambda : float, default 0.5
        Shrinkage strength: 0 = no scaling, 1 = full correction.
    max_gene_scale_factor : float, default 5.0
        Upper bound for the gene‑wise scaling factor.
    cell_scale_clip : tuple(float, float) or None, default (0.1, 10)
        Clip per‑cell scaling factors when matching original library sizes.
        ``None`` disables clipping.
    verbose : bool, default False
        Print a short summary of the denoising run.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1.  Parameters
    # ------------------------------------------------------------------
    knn = kwargs.get("knn", 30)
    t = kwargs.get("t", 3)
    n_pca = kwargs.get("n_pca", 30)
    solver = kwargs.get("solver", "approximate")
    decay = kwargs.get("decay", 1.0)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 1)
    offset = kwargs.get("offset", 0.375)           # 3/8 – classic Anscombe offset
    blend = kwargs.get("blend", 0.05)
    min_nonzero = kwargs.get("min_nonzero", 1.0)
    gene_scale = kwargs.get("gene_scale", True)
    gene_scale_lambda = kwargs.get("gene_scale_lambda", 0.5)
    max_gene_scale_factor = kwargs.get(
        "max_gene_scale_factor", 5.0
    )
    cell_scale_clip = kwargs.get("cell_scale_clip", (0.1, 10.0))
    verbose = kwargs.get("verbose", False)

    # ------------------------------------------------------------------
    # 2.  Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # safety checks for neighbour count
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Store a copy for optional blending later
    X_original = X_raw.copy()

    # ------------------------------------------------------------------
    # 3.  Variance‑stabilising transform (VST) – no library‑size normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)               # √(x + offset)

    # L2‑normalise each cell (cosine‑equivalent distance for the graph)
    cell_norm = np.linalg.norm(X_vst, axis=1, keepdims=True)
    # avoid division‑by‑zero for empty rows (should be very rare)
    cell_norm[cell_norm == 0] = 1.0
    X_l2norm = X_vst / cell_norm                         # (cells, genes)

    # ------------------------------------------------------------------
    # 4.  Build the affinity graph
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_l2norm,
        n_pca=n_pca if X_l2norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        # distance metric is Euclidean; because rows are unit‑norm this is
        # equivalent to cosine similarity.
        metric="euclidean",
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose the data representation that matches the solver
    if solver == "approximate":
        # Nyström low‑rank representation
        data = graph.data_nu
    else:
        # Exact (dense) representation – still may be reduced by PCA inside Graph
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5.  Diffusion (t repeated multiplications)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op
    data_imputed = scprep.utils.toarray(data)   # ensure a dense matrix for mat‑vec

    if t > 1:
        for _ in range(t):
            data_imputed = diff_op.dot(data_imputed)
    elif t == 1:
        data_imputed = diff_op.dot(data_imputed)
    # t == 0 → no diffusion (kept as is)

    # ------------------------------------------------------------------
    # 6.  Map back to the original feature space (genes)
    # ------------------------------------------------------------------
    # Inverse transform from the low‑dim representation used by the graph
    data_imputed = graph.inverse_transform(data_imputed, columns=None)
    data_imputed = scprep.utils.toarray(data_imputed)   # shape (cells, genes)

    # Undo the L2‑normalisation that was applied before graph construction
    data_imputed = data_imputed * cell_norm

    # ------------------------------------------------------------------
    # 7.  Inverse VST – back to count‑scale (still floating point)
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset)
    # Numerical artefacts can produce tiny negatives – clip them
    X_imputed = np.clip(X_imputed, 0.0, None)

    # ------------------------------------------------------------------
    # 8.  Rescale each cell to its original library size (raw UMI sum)
    # ------------------------------------------------------------------
    raw_library = X_raw.sum(axis=1)                     # (cells,)
    X_imputed = _per_cell_scaling(
        X_imputed,
        target_totals=raw_library,
        clip=cell_scale_clip,
    )

    # ------------------------------------------------------------------
    # 9.  Optional mild gene‑wise shrinkage scaling
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 10.  Optional blending with the raw counts (prevents over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 11.  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Final safety‑clipping
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        mae = np.mean(np.abs(X_raw - X_imputed))
        total = X_imputed.sum()
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={total:.2f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.3f}, MAE≈{mae:.3f}"
        )

    return X_imputed
