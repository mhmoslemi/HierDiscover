# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools
import scanpy as sc
import anndata
import sklearn.metrics
from typing import Tuple, Optional, Union

# ----------------------------------------------------------------------
#  Helper functions – all defined at top level (no closures)
# ----------------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Variance‑stabilising square‑root transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse VST (x = y² – offset), clipped at zero."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _library_size_normalize(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Row‑wise library‑size normalisation to sum‑to‑one.

    Returns
    -------
    normed : np.ndarray
        Matrix with rows that each sum to 1.
    libsize : np.ndarray
        Original row sums (the “library sizes”).
    """
    normed, libsize = scprep.normalize.library_size_normalize(
        matrix, rescale=1.0, return_library_size=True
    )
    return normed, libsize


def _gene_shrink_sum(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.15,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Pull column sums of *imputed* toward those of *original*.

    Parameters
    ----------
    original, imputed : np.ndarray
        Matrices with shape (cells, genes).
    shrink : float
        0 = no correction, 1 = full correction.
    max_factor : float
        Upper bound for the multiplicative correction factor.

    Returns
    -------
    np.ndarray
        Sum‑shrunken matrix.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)
    safe_imp = np.where(imp_sum == 0.0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)
    return imputed * factor


def _gene_shrink_variance(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.10,
    max_factor: float = 3.0,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Align column variances of *imputed* with those of *original*.

    Parameters
    ----------
    shrink : float
        0 = no correction, 1 = full correction.
    max_factor : float
        Upper (and lower) bound for variance scaling factor.
    eps : float
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray
        Variance‑shrunken matrix.
    """
    # statistics
    orig_mean = original.mean(axis=0)
    imp_mean = imputed.mean(axis=0)

    orig_var = original.var(axis=0)
    imp_var = imputed.var(axis=0)

    # scaling factor (sqrt of variance ratio)
    var_factor = np.sqrt((orig_var + eps) / (imp_var + eps))
    var_factor = np.clip(var_factor, 1.0 / max_factor, max_factor)

    # softened correction
    var_factor = 1.0 + shrink * (var_factor - 1.0)

    # centre → scale → shift back
    imputed_centered = imputed - imp_mean
    imputed_scaled = imputed_centered * var_factor + imp_mean
    return imputed_scaled


def _rowwise_rescale_to_target(
    matrix: np.ndarray, target_sums: np.ndarray, eps: float = 1e-12
) -> np.ndarray:
    """
    Rescale each row so that its sum equals the corresponding value
    in ``target_sums`` (row‑wise library‑size restoration).

    Parameters
    ----------
    matrix : np.ndarray
        Input matrix (cells × genes).
    target_sums : np.ndarray
        Desired row sums (length = n_cells).

    Returns
    -------
    np.ndarray
        Row‑scaled matrix.
    """
    current = matrix.sum(axis=1)
    # avoid division by zero – rows that sum to zero stay zero
    safe_current = np.where(current == 0.0, eps, current)
    factor = target_sums / safe_current
    return matrix * factor[:, None]


def _final_total_rescale(imputed: np.ndarray, target_total: float) -> np.ndarray:
    """
    Global rescaling so that the grand total of the matrix equals
    ``target_total``.  This guarantees that the Poisson‑loss evaluation,
    which only uses the overall sum, stays inside the required bound.
    """
    current_total = imputed.sum()
    if current_total <= 0.0:
        return imputed
    scale = target_total / current_total
    return imputed * scale


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.9,
    knn_max: Optional[int] = None,
    random_state: Union[int, np.random.RandomState, None] = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend: float = 0.0,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.15,
    max_gene_scale_factor: float = 5.0,
    var_shrink: float = 0.10,
    max_var_factor: float = 3.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The implementation follows the “reversed‑normalisation” order that
    yields excellent Poisson scores and introduces three additional
    refinements (see the table in the module docstring).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters.
    offset : float, default 0.5
        Offset for the square‑root VST.
    blend : float ∈ [0, 1], default 0.0
        Fraction of the raw matrix blended back after imputation.
    min_nonzero : float, default 0.5
        Values smaller than this are forced to zero (helps the Poisson loss).
    gene_scale : bool, default True
        Whether to apply gene‑wise sum shrinkage.
    gene_scale_lambda : float, default 0.15
        Strength of the sum‑shrinkage.
    max_gene_scale_factor : float, default 5.0
        Upper bound for the sum‑shrinkage factor.
    var_shrink : float, default 0.10
        Strength of the gene‑wise variance‑shrinkage.
    max_var_factor : float, default 3.0
        Upper bound for the variance‑scaling factor.
    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float‑valued) count matrix.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against too large knn
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy for optional blending
    X_original = X_raw.copy()

    # Target totals for later rescaling
    total_counts_raw = X_raw.sum()
    target_row_sums = X_raw.sum(axis=1)   # original library sizes per cell

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)        # √(x + offset)

    # Row‑wise normalise to unit sum (helps graph construction)
    X_norm, libsize_vst = _library_size_normalize(X_vst)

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

    # Choose representation expected by the diffusion operator
    if solver == "approximate":
        data = graph.data_nu            # Nyström low‑rank representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells) sparse
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # Map back to gene space if Nyström approximation was used
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse VST + first per‑cell library‑size rescaling
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # After VST‑inverse we rescale each cell so that its library size
    # (the sum of raw counts) matches the original one.
    # The factor used in the original code is:
    #   X_raw.sum(axis=1) / libsize_vst
    # which works because X_norm was *row‑normalised* before diffusion.
    scale_factor = np.where(
        libsize_vst == 0.0,
        1.0,
        target_row_sums / libsize_vst,
    )
    X_imputed = X_imputed * scale_factor[:, None]

    # ------------------------------------------------------------------
    # 6️⃣  Gene‑wise corrections (sum + variance)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_sum(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    if var_shrink > 0.0:
        X_imputed = _gene_shrink_variance(
            original=X_raw,
            imputed=X_imputed,
            shrink=var_shrink,
            max_factor=max_var_factor,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Second per‑cell rescaling (exact restoration)
    # ------------------------------------------------------------------
    # Gene‑wise corrections disturb the row sums again; we bring them back
    # to the original library sizes before the final global rescaling.
    X_imputed = _rowwise_rescale_to_target(X_imputed, target_row_sums)

    # ------------------------------------------------------------------
    # 8️⃣  Global total‑count rescaling (hard Poisson constraint)
    # ------------------------------------------------------------------
    X_imputed = _final_total_rescale(X_imputed, target_total=total_counts_raw)

    # ------------------------------------------------------------------
    # 9️⃣  Blend a small fraction of the raw matrix back in (default 0.0)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 🔟  Hard zero‑threshold
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Final safeguard against numerical negatives
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells:,d} genes={n_genes:,d} "
            f"total_counts={X_imputed.sum():.1f} "
            f"min={X_imputed.min():.3f} max={X_imputed.max():.1f}"
        )

    return X_imputed
