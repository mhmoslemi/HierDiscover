# -*- coding: utf-8 -*-
"""
Enhanced MAGIC‑style denoising for scRNA‑seq count matrices.

The routine works in log‑CPM space – the same space used for the MSE
evaluation – and therefore aligns the optimisation objective with the
evaluation metric.  It also keeps per‑cell library‑size variation, which
is crucial for the Poisson‑NLL constraint.

Dependencies:
    - numpy
    - scipy
    - scprep
    - graphtools
    - sklearn
    - scanpy (only for type hints, not required at runtime)
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Optional, Tuple, Union

# ----------------------------------------------------------------------
# Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _log_transform(cpm: np.ndarray) -> np.ndarray:
    """log1p transform used as variance stabiliser for CPM data."""
    return np.log1p(cpm)


def _log_inverse(log_cpm: np.ndarray) -> np.ndarray:
    """Inverse of the log1p transform – returns CPM values."""
    return np.expm1(log_cpm)


def _library_normalize_to_target(
    counts: np.ndarray, target_sum: float = 1e4
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simple CPM‑style library‑size normalisation.

    Parameters
    ----------
    counts : (cells, genes) array‑like, raw integer counts
    target_sum : float, the total count each cell should sum to after
                normalisation (default 10 000, the same value used in the
                evaluation code).

    Returns
    -------
    cpm : np.ndarray, shape (cells, genes)
        Normalised matrix where each row sums to ``target_sum``.
    libsize : np.ndarray, shape (cells,)
        Original library sizes (row sums of ``counts``).
    """
    counts = scprep.utils.toarray(counts).astype(np.float64)
    libsize = counts.sum(axis=1)
    # Protect against division by zero – a cell with no counts will stay zero.
    safe_lib = np.where(libsize == 0, 1.0, libsize)
    scale = target_sum / safe_lib
    cpm = counts * scale[:, None]
    return cpm, libsize


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.3,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that moves the column sums of the imputed
    matrix toward those of the original raw counts.

    Parameters
    ----------
    original : (cells, genes) array, raw counts
    imputed  : (cells, genes) array, denoised counts
    shrink   : float, strength of the shrinkage (0 = no scaling,
               1 = full correction)
    max_factor : float, hard cap for the scaling factor to avoid exploding
                 values.

    Returns
    -------
    scaled : np.ndarray, same shape as ``imputed``
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)
    # Avoid division‑by‑zero when a gene disappears completely after
    # diffusion.
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    target_sum: float = 1e4,
    blend: float = 0.02,
    min_nonzero: float = 0.1,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.2,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    pipeline that works directly in the log‑CPM space.

    The function respects the “reversed normalisation” ordering that was
    shown to give the best Poisson‑NLL performance.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see `graphtools`
        documentation).
    target_sum : float, optional (default 1e4)
        CPM scaling factor used during normalisation.  The same value is
        employed by the official MSE evaluation.
    blend : float in [0, 1] (default 0.02)
        Fraction of the original raw matrix to blend back after imputation –
        helps retain a small amount of sparsity.
    min_nonzero : float (default 0.1)
        Values below this are forced to zero after the whole pipeline.
    gene_scale : bool (default True)
        Whether to apply a mild gene‑wise shrinkage that aligns column sums
        with the original raw matrix.
    gene_scale_lambda : float (default 0.2)
        Strength of the gene‑wise shrinkage.
    max_gene_scale_factor : float (default 5.0)
        Upper bound for the per‑gene scaling factor.
    verbose : bool (default False)
        Print a short diagnostic line with basic statistics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑valued, still in the original count
        space – i.e. comparable to the raw input).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knk * 2

    # Preserve a copy for optional blending later
    X_original = X_raw.copy()

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation → CPM → log1p
    # ------------------------------------------------------------------
    # CPM with the SAME target sum used in the MSE evaluation (10 000)
    X_cpm, libsize_raw = _library_normalize_to_target(X_raw, target_sum=target_sum)

    # Log‑transform (variance stabilisation)
    X_log = _log_transform(X_cpm)      # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_log,
        n_pca=n_pca if X_log.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Select the representation used for diffusion
    if solver == "approximate":
        data = graph.data_nu               # low‑rank Nyström representation
    else:
        # Exact representation (dense or sparse)
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells) – row‑stochastic
    # Convert data to dense array for the multiplication loop (fast for
    # moderate sized data).  ``scprep.utils.toarray`` works for both dense
    # and sparse inputs.
    imputed = scprep.utils.toarray(data)

    for _ in range(t):
        imputed = diff_op.dot(imputed)

    # If we used the Nyström approximation we have to map back to gene space.
    if solver == "approximate":
        imputed = graph.inverse_transform(imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse log‑transform → back to CPM → restore original library size
    # ------------------------------------------------------------------
    X_cpm_imputed = _log_inverse(imputed)          # back to CPM scale

    # After the non‑linear inverse transformation the per‑cell sums are no
    # longer equal to ``target_sum``.  Rescale each cell so that its total
    # matches the original (raw) library size – this restores the realistic
    # per‑cell capture‑efficiency variation that is vital for the Poisson
    # loss.
    cell_sums = X_cpm_imputed.sum(axis=1)
    safe_sums = np.where(cell_sums == 0, 1.0, cell_sums)
    scale_factors = libsize_raw / safe_sums          # shape (cells,)
    X_imputed = X_cpm_imputed * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 6️⃣  Gene‑wise shrinkage (optional, mild)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Blend a small fraction of the raw counts back in
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 8️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical noise may lead to tiny negative values – clip them.
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={total:.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
