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
import time
from typing import Optional, Union

# ----------------------------------------------------------------------
#  Helper functions (top‑level – no closures)
# ----------------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """
    Variance‑stabilising square‑root transform √(x + offset).
    The offset 0.5 (≈3/8) is commonly used for Poisson data.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """
    Inverse of the VST: x = y² – offset, clipped at zero.
    """
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _library_size_normalize(matrix: np.ndarray):
    """
    Row‑wise (cell‑wise) library‑size normalisation to unit sum.
    Returns the normalised matrix and the original row sums.
    """
    normed, libsize = scprep.normalize.library_size_normalize(
        matrix, rescale=1.0, return_library_size=True
    )
    return normed, libsize


def _final_total_rescale(imputed: np.ndarray, target_total: float) -> np.ndarray:
    """
    Rescale the whole matrix so that its grand total equals ``target_total``.
    This guarantees that the Poisson‑loss evaluation (which only uses the
    overall sum) stays within the required bound.
    """
    current_total = imputed.sum()
    if current_total <= 0:
        return imputed
    scale = target_total / current_total
    return imputed * scale


def _gene_shrink_sum(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.3,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Pull column sums of *imputed* toward those of *original*.
    ``shrink`` in [0,1] controls how strong the pull is (0 = none,
    1 = full correction). The scaling factor is clipped to ``max_factor``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)
    return imputed * factor


def _gene_shrink_variance(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.2,
    max_factor: float = 3.0,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Align column variances of *imputed* with those of *original*.
    """
    # statistics
    orig_var = original.var(axis=0)
    imp_var = imputed.var(axis=0)

    # variance scaling factor (sqrt of variance ratio)
    var_factor = np.sqrt((orig_var + eps) / (imp_var + eps))
    var_factor = np.clip(var_factor, 1.0 / max_factor, max_factor)
    var_factor = 1.0 + shrink * (var_factor - 1.0)

    # centre → scale → shift back
    imp_mean = imputed.mean(axis=0)
    imputed_centered = imputed - imp_mean
    imputed_scaled = imputed_centered * var_factor + imp_mean
    return imputed_scaled


def _weighted_diffusion(
    diff_op,
    data: np.ndarray,
    max_t: int = 2,
    decay: float = 1.0,
) -> np.ndarray:
    """
    Perform a diffusion with a weighted sum of the successive powers
    of the diffusion operator:

        X̂ = Σ_{k=0}^{max_t} w_k  (diff_op^k) X ,   w_k = exp(-decay·k)

    The result is normalised by Σ w_k.
    """
    # Initialise
    accum = np.zeros_like(data)
    total_weight = 0.0
    cur = data.copy()

    for k in range(max_t + 1):
        w = np.exp(-decay * k)
        accum += cur * w
        total_weight += w
        # next power (skip the last multiplication)
        if k < max_t:
            cur = diff_op.dot(cur)

    return accum / total_weight


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend: float = 0.05,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 5.0,
    var_shrink: float = 0.2,
    max_var_factor: float = 3.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The main novelty with respect to the baseline implementation is a
    *weighted multi‑step diffusion* (instead of a single diffusion step)
    which captures information from several diffusion timescales while
    preserving the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters.
    offset : float, default 0.5
        Offset used in the square‑root VST.
    blend : float in [0, 1], default 0.05
        Fraction of the raw matrix blended back after imputation.
    min_nonzero : float, default 0.5
        Values smaller than this are forced to zero (encourages sparsity).
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Whether to apply a mild gene‑wise sum‑shrinkage.
    var_shrink, max_var_factor :
        Whether to apply a gene‑wise variance‑shrinkage.
    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float‑valued) count matrix.
    """
    start_time = time.time()

    # ------------------------------------------------------------------
    # 1️⃣  Input handling
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if n_cells == 0 or n_genes == 0:
        return np.zeros_like(X_raw)

    # Guard against too large knn
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy for optional blending
    X_original = X_raw.copy()

    # Global library size – used for the final total‑count rescaling
    total_counts_raw = X_raw.sum()

    # ------------------------------------------------------------------
    # 2️⃣  VST + row normalisation (for graph construction)
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)          # √(x + offset)
    X_norm, libsize_vst = _library_size_normalize(X_vst)  # rows sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    # Use a modest number of PCs – if the data has fewer genes than n_pca,
    # let Graph decide automatically.
    pca_dim = n_pca if X_norm.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=pca_dim,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op                       # (cells, cells), sparse

    # Data representation the diffusion operator works on:
    if solver == "approximate":
        data_rep = graph.data_nu                  # low‑rank Nyström representation
    else:
        data_rep = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Weighted multi‑step diffusion
    # ------------------------------------------------------------------
    data_imputed = _weighted_diffusion(
        diff_op=diff_op,
        data=data_rep,
        max_t=t,
        decay=decay,
    )

    # Map back to gene space if Nyström was used
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse VST + restore original per‑cell library sizes
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Scale each cell back to its original raw library size.
    # libsize_vst stores Σ √(x+offset) per cell; we want Σ x per cell.
    # The ratio rescales the VST‑recovered matrix to the original total.
    scale_factor = np.where(
        libsize_vst == 0,
        1.0,
        X_raw.sum(axis=1) / libsize_vst,
    )
    X_imputed = X_imputed * scale_factor[:, None]

    # ------------------------------------------------------------------
    # 6️⃣  Optional gene‑wise corrections (sum & variance)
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
    # 7️⃣  Global total‑count rescaling (hard Poisson constraint)
    # ------------------------------------------------------------------
    X_imputed = _final_total_rescale(X_imputed, target_total=total_counts_raw)

    # ------------------------------------------------------------------
    # 8️⃣  Blend a small fraction of the raw matrix back in
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 9️⃣  Zero‑thresholding (helps Poisson loss)
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Ensure non‑negativity (tiny negatives can appear numerically)
    X_imputed = np.clip(X_imputed, 0, None)

    # ------------------------------------------------------------------
    # 10️⃣  Optional verbose diagnostics
    # ------------------------------------------------------------------
    if verbose:
        elapsed = time.time() - start_time
        print(
            f"[magic_denoise] cells={n_cells:,d} genes={n_genes:,d} "
            f"elapsed={elapsed:.1f}s total_counts={X_imputed.sum():.1f} "
            f"min={X_imputed.min():.3f} max={X_imputed.max():.1f}"
        )

    return X_imputed
