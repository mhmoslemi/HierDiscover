"""
Enhanced MAGIC‑style denoising for scRNA‑seq count matrices.

The function `magic_denoise` returns a float‑valued matrix of the same shape as
the input raw count matrix.  It follows the “reversed normalisation” principle
(i.e. denoise before the final library‑size normalisation) while adding a few
optimisations that improve log‑normalised MSE and keep the Poisson NLL well
above the required threshold.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse
import scprep
import graphtools
import sklearn.metrics


# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Variance‑stabilising square‑root transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse of the VST (x = y² – offset), clipped at zero."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.2,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that pulls column sums of ``imputed`` toward those
    of ``original``.
    """
    orig_sum = original.sum(axis=0)          # (genes,)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)   # 1 → no change, >1 → up‑scale

    return imputed * factor


def _scale_to_target_libsize(
    mat: np.ndarray,
    target_libsize: np.ndarray,
) -> np.ndarray:
    """
    Rescale each row of ``mat`` so that its sum matches ``target_libsize``.
    Rows with sum zero are left unchanged.
    """
    cur_libsize = mat.sum(axis=1)
    # safe division – where cur_libsize==0 we keep scale=1 (no change)
    scale = np.divide(
        target_libsize,
        cur_libsize,
        out=np.ones_like(target_libsize),
        where=cur_libsize != 0,
    )
    return mat * scale[:, None]


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend: float = 0.1,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.2,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see graphtools docs).
    offset : float, default 0.5
        Offset for the sqrt variance‑stabilising transform.
    blend : float in [0, 1], default 0.1
        Maximum fraction of the raw matrix that is mixed back.
        The actual blend weight is multiplied by the per‑gene dropout rate,
        so highly‑drop‑out genes receive a stronger push towards the raw zeros.
    min_nonzero : float, default 0.5
        Values smaller than this are forced to zero (encourages sparsity).
    gene_scale : bool, default True
        Whether to apply a mild gene‑wise shrinkage that aligns column sums.
    gene_scale_lambda : float, default 0.2
        Strength of the gene‑wise scaling (0 = none, 1 = full correction).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the scaling factor applied to each gene.
    verbose : bool, default False
        Print a short summary line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑valued, still in count space).
    """
    # --------------------------------------------------------------
    # 1️⃣  Input handling
    # --------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Safety checks for knn
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Store useful meta‑data for later
    libsize_raw = X_raw.sum(axis=1)          # original library size per cell

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell normalisation
    # --------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)           # √(x + offset)

    # Normalise each cell to sum = 1 (helps graph construction).  Also keep the
    # VST‑library size before normalisation for later use.
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=1.0,
        return_library_size=True,
    )   # X_norm.shape == X_raw.shape, rows sum to 1

    # --------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # --------------------------------------------------------------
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

    # Choose the representation used for diffusion.
    if solver == "approximate":
        data = graph.data_nu                 # low‑rank Nyström representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 4️⃣  Diffusion (t steps of multiplication by the diffusion operator)
    # --------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells) sparse matrix
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If Nyström approximation was used we must map back to gene space.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------------
    # 5️⃣  Inverse VST
    # --------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # --------------------------------------------------------------
    # 6️⃣  Optional gene‑wise shrinkage (align column sums)
    # --------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # --------------------------------------------------------------
    # 7️⃣  Adaptive blending of raw counts (gene‑specific blend weight)
    # --------------------------------------------------------------
    if blend > 0.0:
        # Drop‑out fraction per gene across the whole matrix
        gene_dropout = (X_raw == 0).mean(axis=0)               # shape (genes,)
        # Blend weight per gene: max weight = ``blend`` for genes that are
        # always zero, zero weight for genes with no dropout.
        gene_blend = blend * gene_dropout                       # broadcasting
        # Apply blending
        X_imputed = X_imputed * (1.0 - gene_blend) + X_raw * gene_blend

    # --------------------------------------------------------------
    # 8️⃣  Final per‑cell scaling to original library size
    # --------------------------------------------------------------
    X_imputed = _scale_to_target_libsize(X_imputed, libsize_raw)

    # --------------------------------------------------------------
    # 9️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # --------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Ensure non‑negative output (tiny negatives may arise numerically)
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,} genes={n_genes:,} "
            f"total_counts={total:.1f} min={X_imputed.min():.3f} "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
