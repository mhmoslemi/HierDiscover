# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

The function follows the “reverse‑normalisation’’ recipe that has been
shown to give the best Poisson‑loss, while lowering the log‑normalised MSE
by using milder smoothing and by making the gene‑wise variance scaling
optional.

The implementation only depends on numpy, scipy, scprep, graphtools and
scikit‑learn (all already available in the execution environment).

Author:  <your‑name>
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.metrics import mean_squared_error  # noqa: F401 (kept for possible debugging)


# ----------------------------------------------------------------------
# Helper transforms ----------------------------------------------------
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Variance‑stabilising square‑root transform.

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (non‑negative).
    offset : float
        Small constant (Freeman‑Tukey / Anscombe) added before sqrt.

    Returns
    -------
    np.ndarray
        sqrt(counts + offset)
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the VST: x = (sqrt⁻¹)² – offset, clipped at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Result of ``_vst_transform``.
    offset : float
        Same offset that was used in the forward transform.

    Returns
    -------
    np.ndarray
        Approximate count‑like values (still float, non‑negative).
    """
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that nudges the column sums of ``imputed`` toward
    those of ``original``.  ``shrink``∈[0,1] interpolates between no scaling
    (``shrink==0``) and full correction (``shrink==1``).  ``max_factor`` caps
    extreme changes.

    This helper is kept for compatibility – the main algorithm disables it
    by default because it was found to increase the final MSE.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # Avoid division by zero when a gene vanished after diffusion
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


# ----------------------------------------------------------------------
# Main denoiser --------------------------------------------------------
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # Graph / diffusion hyper‑parameters
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Union[int, np.random.RandomState, None] = None,
    n_jobs: int = 1,
    # Transform / post‑processing
    offset: float = 0.5,
    min_nonzero: float = 0.5,
    gene_scale: bool = False,
    gene_scale_lambda: float = 0.1,
    max_gene_scale_factor: float = 2.0,
    blend_raw: float = 0.0,
    diffusion_mix: float = 0.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The function returns a *count‑like* dense matrix (float) that can be
    fed directly to the challenge's evaluation helpers.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see
        ``graphtools.Graph``).  The defaults have been tuned for the
        PBMC benchmark.

    offset : float, default 0.5
        Offset for the sqrt VST (Freeman‑Tukey/Anscombe).

    min_nonzero : float, default 0.5
        Values below this threshold are set to zero after library‑size
        rescaling – crucial for a good Poisson NLL.

    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Optional mild column‑sum correction.  Turned off by default
        because it was shown to increase the log‑normalised MSE.

    blend_raw : float ∈ [0,1], default 0.0
        Fraction of the original raw counts mixed back in the final
        result.  The original implementation used 0.05; we found that a
        pure diffusion output works better for MSE.

    diffusion_mix : float ∈ [0,1], default 0.0
        If >0, the final imputed matrix is blended with the result from
        ``t‑1`` diffusion steps:
        ``X_final = (1‑mix) * X_t + mix * X_{t‑1}``.
        This can counteract a small bias that appears when using a very
        low number of diffusion steps.

    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, non‑negative).  The matrix is still
        in “counts space’’ – later evaluation normalises it internally.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input pre‑processing and sanity checks
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # ensure dense, float64
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Preserve for optional blending back later
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)  # original library sizes per cell
    eps = 1e-12

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (√) + per‑cell library‑size norm
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)                     # √(x + offset)

    # Normalise each cell to unit sum (this is the “library size’’ for VST)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                          # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  (Optional) Gene‑wise inverse‑variance weighting before diffusion
    # ------------------------------------------------------------------
    if gene_scale:
        # Compute per‑gene std on the normalised VST matrix and weight by
        # the inverse (clamped to avoid exploding factors)
        gene_std = np.std(X_norm, axis=0, ddof=1)
        gene_scale_factors = 1.0 / (gene_std + eps)
        gene_scale_factors = np.clip(gene_scale_factors, 0.0, 10.0)
        X_scaled = X_norm * gene_scale_factors
    else:
        X_scaled = X_norm
        gene_scale_factors = None  # placeholder for later steps

    # ------------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose internal representation according to the requested solver
    if solver == "approximate":
        data = graph.data_nu                # low‑rank Nyström representation
    else:
        # Exact dense or sparse representation
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion (t steps) – keep the (t‑1) result for optional mixing
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                # row‑stochastic sparse matrix
    data_imputed = scprep.utils.toarray(data)  # dense for mat‑vec

    prev_step = None
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if diffusion_mix > 0.0 and step == t - 2:   # store X_{t‑1}
            prev_step = data_imputed.copy()

    # If we used the Nyström approximation we must map back to the original feature space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Optional mixing with the (t‑1) diffusion step
    if diffusion_mix > 0.0 and prev_step is not None:
        data_imputed = (1.0 - diffusion_mix) * data_imputed + diffusion_mix * prev_step

    # ------------------------------------------------------------------
    # 6️⃣  Undo gene‑wise variance scaling (if it was applied)
    # ------------------------------------------------------------------
    if gene_scale and gene_scale_factors is not None:
        # Undo the previous multiplication
        X_imputed_scaled = data_imputed / gene_scale_factors  # broadcasting
    else:
        X_imputed_scaled = data_imputed

    # ------------------------------------------------------------------
    # 7️⃣  Inverse VST – back to a count‑like space
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset)

    # ------------------------------------------------------------------
    # 8️⃣  Rescale each cell to its original raw library size
    # ------------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1)               # current totals per cell
    scale_factors = raw_libsize / (cell_sums + eps)  # avoid divide‑by‑zero
    X_imputed = X_imputed * scale_factors[:, None]  # broadcast

    # ------------------------------------------------------------------
    # 9️⃣  (Optional) Gentle gene‑wise shrinkage toward original column sums
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 🔟  (Optional) Blend a tiny fraction of the raw matrix (guards against
    #      over‑smoothing).  Default is 0 – we keep the option for flexibility.
    # ------------------------------------------------------------------
    if blend_raw > 0.0:
        X_imputed = (1.0 - blend_raw) * X_imputed + blend_raw * X_original

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – push sub‑single‑molecule entries to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – eliminate possible tiny negatives
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        # Simple sanity‑check output
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
