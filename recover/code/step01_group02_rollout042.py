# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function fulfils the required signature `magic_denoise(X, **kwargs)` and returns a
denoised count matrix of the same shape as the input.  It is deliberately written
without any file I/O, closures or external network access.
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
import scipy.sparse


# ----------------------------------------------------------------------
# Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Variance‑stabilising square‑root transform.

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (non‑negative).
    offset : float
        Small constant added before the square‑root (Anscombe‑type offset).

    Returns
    -------
    np.ndarray
        ``sqrt(counts + offset)``.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the VST used above: ``x = y**2 - offset`` with clipping at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Data after the VST.
    offset : float
        The same offset that was used for the forward transform.

    Returns
    -------
    np.ndarray
        Approximate raw counts (still floating point).
    """
    inv = np.square(transformed) - offset
    return np.clip(inv, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that nudges the column sums of ``imputed`` toward those
    of ``original``.  The scaling factor is limited to ``max_factor`` and interpolated
    with ``shrink`` (0 = no scaling, 1 = full correction).

    Parameters
    ----------
    original : np.ndarray
        Original count matrix (cells × genes).
    imputed : np.ndarray
        Imputed matrix of the same shape.
    shrink : float
        Interpolation strength in [0, 1].
    max_factor : float
        Upper bound for the column‑wise scaling factor.

    Returns
    -------
    np.ndarray
        Scaled imputed matrix.
    """
    orig_sum = original.sum(axis=0)           # shape (genes,)
    imp_sum = imputed.sum(axis=0)             # shape (genes,)

    # Guard against division‑by‑zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp               # raw correction factor
    factor = np.clip(factor, 0.0, max_factor)  # limit extreme values

    # Interpolate with the identity (no scaling)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor                     # broadcasting over cells


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(X, **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The implementation follows the recommendations from the benchmark:
    1. Apply a variance‑stabilising (square‑root) transform.
    2. Normalise each cell to a common target (median VST library size).
    3. Build a k‑NN affinity graph with optional Nyström approximation.
    4. Diffuse the data using two scales (t=1 and t=`t`), then average.
    5. Invert the VST and re‑scale each cell to its original raw library size.
    6. (Optional) gentle gene‑wise shrinkage.
    7. (Optional) blend a user‑specified fraction of the original counts.
    8. Zero‑out sub‑single‑molecule values (default < 1).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    **kwargs
        Optional hyper‑parameters (all have sensible defaults).

        - knn : int, default 30
        - t : int, default 2               (depth of the second diffusion scale)
        - n_pca : int, default 30
        - solver : {"approximate", "exact"}, default "approximate"
        - decay : float, default 1.0
        - knn_max : int, default ``2 * knn``
        - random_state : int or ``np.random.RandomState``, optional
        - n_jobs : int, default 1
        - offset : float, default 0.375   (Anscombe offset for sqrt VST)
        - blend : float in [0, 1], default 0.0
        - min_nonzero : float, default 1.0
        - gene_scale : bool, default False
        - gene_scale_lambda : float, default 0.1
        - max_gene_scale_factor : float, default 5.0
        - multi_scale_alpha : float in [0, 1], default 0.5
          (weight of the single‑step diffusion in the multi‑scale average)
        - verbose : bool, default False

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (floating point, still in count space).
    """
    # ------------------------------------------------------------------
    # 1. Parameter handling
    # ------------------------------------------------------------------
    knn = kwargs.get("knn", 30)
    t = kwargs.get("t", 2)                     # diffusion depth for the second scale
    n_pca = kwargs.get("n_pca", 30)
    solver = kwargs.get("solver", "approximate")
    decay = kwargs.get("decay", 1.0)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 1)
    offset = kwargs.get("offset", 0.375)       # 3/8 (Anscombe)
    blend = kwargs.get("blend", 0.0)           # default: pure imputed values
    min_nonzero = kwargs.get("min_nonzero", 1.0)
    gene_scale = kwargs.get("gene_scale", False)
    gene_scale_lambda = kwargs.get("gene_scale_lambda", 0.1)
    max_gene_scale_factor = kwargs.get("max_gene_scale_factor", 5.0)
    multi_scale_alpha = kwargs.get("multi_scale_alpha", 0.5)
    verbose = kwargs.get("verbose", False)

    # ------------------------------------------------------------------
    # 2. Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against pathological knn values
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep original counts for optional blending
    X_original = X_raw.copy()

    # ------------------------------------------------------------------
    # 3. VST + library normalisation (to a common target)
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)                # sqrt(x + offset)

    # Compute median VST library size and normalise all cells to that target.
    sqrt_sums = X_vst.sum(axis=1)                         # per‑cell VST sums
    median_sqrt = np.median(sqrt_sums)

    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=median_sqrt,
        return_library_size=False,
    )                                                     # rows now sum to median_sqrt

    # ------------------------------------------------------------------
    # 4. Build affinity graph (MAGIC)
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

    # Choose the representation on which to apply diffusion
    if solver == "approximate":
        embed = graph.data_nu                     # low‑rank Nyström basis (cells × components)
    else:
        embed = scprep.utils.toarray(graph.data)   # dense matrix (cells × genes or PCA)

    diff_op = graph.diff_op                      # (cells × cells) sparse row‑stochastic matrix

    # ------------------------------------------------------------------
    # 5. Multi‑scale diffusion
    # ------------------------------------------------------------------
    # 5.1 Single‑step diffusion (t=1)
    data_t1 = diff_op.dot(embed)

    # 5.2 Deeper diffusion (t steps, default t=2)
    if t > 1:
        data_t2 = embed.copy()
        for _ in range(t):
            data_t2 = diff_op.dot(data_t2)
    else:
        data_t2 = data_t1.copy()   # when t==1 both scales are identical

    # Weighted average of the two diffusion depths
    data_combined = multi_scale_alpha * data_t1 + (1.0 - multi_scale_alpha) * data_t2

    # If we used the Nyström approximation we must map back to the original gene space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_combined, columns=None)
    else:
        data_imputed = data_combined

    # ------------------------------------------------------------------
    # 6. Inverse VST and per‑cell re‑scaling to raw library sizes
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset)      # back to (approx.) counts

    # Scale each cell so that its total matches the original raw library size
    raw_libsize = X_raw.sum(axis=1)                      # shape (cells,)
    imputed_libsize = X_imputed.sum(axis=1)              # shape (cells,)

    # Avoid division‑by‑zero – cells that become all‑zero get a scaling factor of zero
    scale_factors = np.divide(
        raw_libsize,
        imputed_libsize,
        out=np.zeros_like(raw_libsize),
        where=imputed_libsize != 0,
    )
    X_imputed = X_imputed * scale_factors[:, None]       # broadcast over genes

    # ------------------------------------------------------------------
    # 7. Optional gene‑wise shrinkage (mild correction of column‑sum drift)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 8. Optional blending with the raw counts (pre‑vents possible over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 9. Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Ensure non‑negative output (numerical artefacts may produce tiny negatives)
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total_counts = X_imputed.sum()
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={total_counts:.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
