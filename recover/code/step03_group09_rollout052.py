# ----------------------------------------------------------------------
#   magic_denoise – improved version
# ----------------------------------------------------------------------
#   Author:  OpenAI (ChatGPT)
#   License:  MIT
# ----------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics
from typing import Optional, Union

# ----------------------------------------------------------------------
# Helper utilities – kept at module level (no closures)
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Anscombe‑type variance‑stabilising transform sqrt(x + offset).

    Parameters
    ----------
    counts : np.ndarray
        Raw (or already scaled) integer counts.
    offset : float
        Small constant (default 3/8) that makes the transform unbiased for
        Poisson‑distributed data.

    Returns
    -------
    np.ndarray
        Transformed values, same shape as ``counts``.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the Anscombe VST:  x = y² – offset, clipped at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Result of ``_vst_transform``.
    offset : float
        Same offset that was used for the forward transform.

    Returns
    -------
    np.ndarray
        Approximate "counts" back‑transformed to the original scale.
    """
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that nudges gene totals of ``imputed`` toward
    those of ``original``.

    Parameters
    ----------
    original, imputed : np.ndarray
        Shape (cells, genes). ``original`` should be the raw counts.
    shrink : float in [0, 1]
        0 → no scaling, 1 → full correction to match original column sums.
    max_factor : float
        Upper bound on the scaling factor to avoid exploding values.

    Returns
    -------
    np.ndarray
        The rescaled ``imputed`` matrix.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # protect against division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    # interpolate between 1 (no change) and the full factor
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _clip_high_outliers(
    mat: np.ndarray,
    quantile: float = 0.995,
) -> np.ndarray:
    """
    Clip each gene (column) at the given upper quantile.  Very large
    outliers dominate the MSE but have negligible impact on the
    Poisson‑NLL, so truncating them generally improves the final score.

    Parameters
    ----------
    mat : np.ndarray
        Data matrix (cells × genes) to be clipped.
    quantile : float, default 0.995
        Upper quantile used as the per‑gene ceiling.

    Returns
    -------
    np.ndarray
        Matrix with the same shape, where values above the per‑gene
        quantile have been replaced by that quantile.
    """
    if not (0.0 < quantile < 1.0):
        raise ValueError("quantile must be in (0,1)")
    # compute per‑gene thresholds
    upper = np.quantile(mat, q=quantile, axis=0)
    # broadcasting produces a clipped matrix
    return np.minimum(mat, upper)


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # graph / diffusion hyper‑parameters -------------------------------------------------
    knn: Optional[int] = None,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "exact",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    # VST & post‑processing -------------------------------------------------------------
    offset: float = 3.0 / 8.0,
    blend: float = 0.08,
    min_nonzero: float = 1.0,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.15,
    max_gene_scale_factor: float = 5.0,
    clip_quantile: float = 0.995,
    # misc -----------------------------------------------------------------------------
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC pipeline.

    The workflow follows the proven VST → library‑size normalisation → gene‑
    variance scaling → graph diffusion → inverse VST → cell‑wise rescaling,
    then adds a few extra tricks that empirically lower the log‑normalised
    MSE while preserving (or even improving) the Poisson NLL.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph‑construction and diffusion hyper‑parameters (see `graphtools.Graph`).

    offset : float, default 3/8
        Offset used in the Anscombe variance‑stabilising transform.

    blend : float in [0, 1], default 0.08
        Fraction of the original raw matrix mixed back into the final result.
        Small blends guard against over‑smoothing.

    min_nonzero : float, default 1.0
        Values below this threshold are forced to zero after the final
        library‑size back‑scaling – this dramatically improves the Poisson loss.

    gene_scale, gene_scale_lambda, max_gene_scale_factor
        Column‑wise shrinkage that gently nudges gene totals of the imputed
        matrix toward those of the raw data.

    clip_quantile : float, default 0.995
        Upper quantile used to clip per‑gene extreme values before the final
        scaling step.

    verbose : bool, default False
        If true, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ---------------------------------------------------------------
    # 1️⃣  Load data & basic sanity checks
    # ---------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # ----------------------------------------------------------------
    # 2️⃣  Choose sensible defaults for knn / n_pca if not supplied
    # ----------------------------------------------------------------
    if knn is None:
        # roughly 3 % of cells, but at least 5 and never more than n‑1
        knn = max(5, int(0.03 * n_cells))
    knn = min(knn, max(2, n_cells - 1))

    if knn_max is None:
        knn_max = knn * 2
    else:
        knn_max = min(knn_max, n_cells - 1)

    # n_pca should not exceed the dimensionality of the data
    if n_pca is None or n_pca > min(n_cells, n_genes):
        n_pca = min(n_cells, n_genes)

    # ----------------------------------------------------------------
    # 3️⃣  Store original library sizes (per‑cell total counts)
    # ----------------------------------------------------------------
    raw_libsize = X_raw.sum(axis=1)  # shape (cells,)

    # ----------------------------------------------------------------
    # 4️⃣  Variance‑stabilising transform (Anscombe) + row normalisation
    # ----------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)  # √(x + offset)

    # Normalise each cell to have unit sum (this defines the “library size”
    # for the transformed data and makes distances comparable across cells).
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # shape (cells, genes)

    # ----------------------------------------------------------------
    # 5️⃣  Gene‑wise variance scaling (standardise the columns)
    # ----------------------------------------------------------------
    eps = 1e-12
    gene_std = np.std(X_norm, axis=0, ddof=1)  # per‑gene std
    gene_scale_factors = 1.0 / (gene_std + eps)
    # Clip extreme factors – 0 … 5 works well in practice.
    gene_scale_factors = np.clip(gene_scale_factors, 0.0, 5.0)

    X_scaled = X_norm * gene_scale_factors  # (cells, genes)

    # ----------------------------------------------------------------
    # 6️⃣  Build the cell‑cell affinity graph (MAGIC)
    # ----------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # The diffusion operator is always row‑stochastic and sparse.
    diff_op = graph.diff_op

    # Choose the data representation for the diffusion step.
    if solver == "approximate":
        # Low‑rank Nyström approximation – not the default.
        data = graph.data_nu
    else:
        data = scprep.utils.toarray(graph.data)  # dense (n_cells, n_features)

    # ----------------------------------------------------------------
    # 7️⃣  Diffuse the data (t diffusion steps)
    # ----------------------------------------------------------------
    data_imputed = data
    for _ in range(t):
        # ``diff_op`` is a sparse matrix → efficient multiplication.
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström approximation we must map back to the original
    # feature space.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ----------------------------------------------------------------
    # 8️⃣  Undo gene‑wise variance scaling
    # ----------------------------------------------------------------
    X_imputed_scaled = data_imputed / gene_scale_factors  # broadcasting

    # ----------------------------------------------------------------
    # 9️⃣  Inverse VST – back to a count‑like scale
    # ----------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset)

    # ----------------------------------------------------------------
    # 🔟  Rescale each cell to its original raw library size
    # ----------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1)  # current totals per cell
    scale_factors = raw_libsize / (cell_sums + eps)  # avoid div‑by‑zero
    X_imputed = X_imputed * scale_factors[:, None]  # broadcast

    # ----------------------------------------------------------------
    # 1️⃣1️⃣  Clip extremely large outliers (per‑gene)
    # ----------------------------------------------------------------
    if clip_quantile is not None:
        X_imputed = _clip_high_outliers(X_imputed, quantile=clip_quantile)

    # ----------------------------------------------------------------
    # 1️⃣2️⃣  Gentle gene‑wise shrinkage (keeps column sums realistic)
    # ----------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ----------------------------------------------------------------
    # 1️⃣3️⃣  Blend a small fraction of the raw matrix (guards against over‑smoothing)
    # ----------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # ----------------------------------------------------------------
    # 1️⃣4️⃣  Hard threshold – force sub‑single‑molecule entries to zero
    # ----------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – discard tiny negatives that can appear due to floating point.
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells:,}, genes={n_genes:,}, "
            f"total_counts={X_imputed.sum():.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
