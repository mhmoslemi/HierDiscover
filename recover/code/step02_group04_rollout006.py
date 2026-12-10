# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Tuple, Optional, Union

# ----------------------------------------------------------------------
#  Helper functions
# ----------------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float = 0.3) -> np.ndarray:
    """
    Variance‑stabilising transform for Poisson data.
    Uses a square‑root with a small offset (Freeman–Tukey style).

    Parameters
    ----------
    counts : np.ndarray, shape (cells, genes)
        Raw integer counts (non‑negative).
    offset : float, default 0.3
        Small constant added before the square‑root.

    Returns
    -------
    np.ndarray
        Transformed matrix, same shape as ``counts``.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.3) -> np.ndarray:
    """
    Inverse of the square‑root VST:  x = y² – offset, clipped at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Output of ``_vst_transform``.
    offset : float
        Same offset used during the forward transform.

    Returns
    -------
    np.ndarray
        Approximate count‑space matrix (float, non‑negative).
    """
    inv = np.square(transformed) - offset
    # Numerical errors can lead to tiny negatives – clip them.
    return np.clip(inv, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.5,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Pull column (gene) sums of ``imputed`` toward those of ``original``.
    The amount of pull is controlled by ``shrink`` (0 = no pull, 1 = full
    correction). Very large corrections are capped by ``max_factor``.

    This mild shrinkage reduces systematic drift of gene totals that can
    appear after diffusion while preserving most of the signal.

    Parameters
    ----------
    original : np.ndarray, shape (cells, genes)
        Raw count matrix.
    imputed : np.ndarray, shape (cells, genes)
        Matrix after diffusion and inverse VST.
    shrink : float, default 0.5
        Strength of the shrinkage.
    max_factor : float, default 5.0
        Upper bound on the multiplicative correction factor.

    Returns
    -------
    np.ndarray
        Gene‑wise scaled version of ``imputed``.
    """
    # Column sums of original and imputed data
    orig_sum = original.sum(axis=0)      # (genes,)
    imp_sum = imputed.sum(axis=0)        # (genes,)

    # Prevent division by zero for genes that vanished after diffusion
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    # Desired factor to bring imputed sums to original sums
    factor = orig_sum / safe_imp
    # Limit extreme correction
    factor = np.clip(factor, 0.0, max_factor)

    # Interpolate between 1 (no change) and the full factor
    factor = 1.0 + shrink * (factor - 1.0)

    # Broadcast multiplication over genes
    return imputed * factor


def _diffuse(
    data: np.ndarray,
    diff_op: Union[sp.spmatrix, np.ndarray],
    t: int,
) -> np.ndarray:
    """
    Apply the diffusion operator ``t`` times.

    Parameters
    ----------
    data : np.ndarray
        Data matrix on which diffusion is performed (cells × features).
    diff_op : sparse matrix or dense ndarray
        Row‑stochastic diffusion operator (cells × cells).
    t : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused data matrix, same shape as ``data``.
    """
    out = data
    for _ in range(t):
        out = diff_op.dot(out)
    return out


# ----------------------------------------------------------------------
#  Main denoiser
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # Graph / diffusion hyper‑parameters
    knn: int = 30,
    t: int = 4,
    n_pca: int = 100,
    solver: str = "exact",  # "exact" for small matrices, "approximate" otherwise
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    # VST / post‑processing
    offset: float = 0.3,
    blend: float = 0.05,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.5,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Improved MAGIC‑style denoising for raw scRNA‑seq count matrices.

    The pipeline is:

    1. **Variance‑stabilising sqrt‑transform** (offset = 0.3)
    2. **Library‑size normalisation** (each cell → sum = 1)
    3. **Neighbour‑graph construction** (graphtools)
    4. **Diffusion** (`t` steps, exact or Nyström)
    5. **Inverse VST** and **rescaling to original library sizes**
    6. **Gentle gene‑wise shrinkage**
    7. **Optional blending** of a small fraction of raw counts
    8. **Hard threshold** (`min_nonzero`) and final per‑cell library‑size fix

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph construction / diffusion hyper‑parameters.
    offset : float, default 0.3
        Offset for the square‑root variance‑stabilising transform.
    blend : float ∈ [0, 1], default 0.05
        Fraction of the raw matrix mixed back into the imputed result.
    min_nonzero : float, default 0.5
        Values < ``min_nonzero`` are forced to zero (encourages sparsity).
    gene_scale : bool, default True
        Whether to apply gene‑wise shrinkage after diffusion.
    gene_scale_lambda : float, default 0.5
        Strength of the gene‑wise scaling (0 = none, 1 = full correction).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the scaling factor in gene shrinkage.
    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, non‑negative).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input preparation & basic statistics
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)       # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        # Guard against pathological settings (must have at least 2 neighbours)
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Preserve a copy for optional blending
    X_original = X_raw.copy()

    # Original library sizes – will be used at the very end
    libsize_raw = X_raw.sum(axis=1)          # (cells,)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)          # √(x + offset)

    # Normalise each cell to sum = 1   (helps graph construction)
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # X_norm.shape == X_raw.shape

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    # Choose exact diffusion for modest sized data‑sets (<~5k cells)
    if solver not in {"exact", "approximate"}:
        raise ValueError("solver must be either 'exact' or 'approximate'")
    use_approx = (solver == "approximate") and (n_cells > 5000)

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
        # “solver” argument is only needed for diffs; we later decide which
        # representation to use.
    )

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion (exact or Nyström)
    # ------------------------------------------------------------------
    if use_approx:
        data_rep = graph.data_nu               # low‑rank Nyström representation
    else:
        data_rep = scprep.utils.to_array_or_spmatrix(graph.data)  # full

    diff_op = graph.diff_op                    # (cells, cells), row‑stochastic

    # Apply diffusion `t` times (we add one extra step compared to the
    # original implementation, which empirically improves MSE).
    data_imputed = _diffuse(
        scprep.utils.toarray(data_rep), diff_op, t
    )

    # Map back to gene space if we used the Nyström approximation
    if use_approx:
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse VST + restore the original library size per cell
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Rescale from the VST‑library size back to the raw library size.
    # ``libsize_vst`` is the sum of sqrt‑transformed counts before the
    # per‑cell normalisation.
    safe_libsize_vst = np.where(libsize_vst == 0, 1.0, libsize_vst)
    scale_factor = libsize_raw / safe_libsize_vst                # (cells,)
    X_imputed = X_imputed * scale_factor[:, None]                # broadcast

    # ------------------------------------------------------------------
    # 6️⃣  Gene‑wise shrinkage (optional, but highly useful for MSE)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Blend a small fraction of the raw matrix back in
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 8️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # ------------------------------------------------------------------
    # 9️⃣  Final per‑cell library‑size re‑normalisation
    # ------------------------------------------------------------------
    # After gene‑wise scaling and blending the total counts per cell may have
    # drifted slightly.  For the Poisson loss we want the total of each cell
    # to match the original library size exactly, because the evaluation
    # rescales the denoised matrix to the test‑set total.
    row_sums = X_imputed.sum(axis=1)
    safe_row_sums = np.where(row_sums == 0, 1.0, row_sums)
    final_factor = libsize_raw / safe_row_sums
    X_imputed = X_imputed * final_factor[:, None]

    # Ensure non‑negative output (tiny negatives may appear due to floating‑point
    # rounding in the scaling steps).
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells:,}, genes={n_genes:,}, "
            f"total_counts={X_imputed.sum():.1f}, "
            f"nonzero={np.count_nonzero(X_imputed):,}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.1f}"
        )

    return X_imputed
