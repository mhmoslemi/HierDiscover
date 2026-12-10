# ------------------------------------------------------------
#  Imports (all allowed in the competition)
# ------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools
import anndata
import sklearn.metrics
from typing import Optional, Union

# ------------------------------------------------------------
#  Helper functions – top level (no closures)
# ------------------------------------------------------------

def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """
    Square‑root variance‑stabilising transform  √(x + offset).

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (float64 expected).
    offset : float, optional
        Small constant (Anscombe‑type). Default 0.5.

    Returns
    -------
    np.ndarray
        Transformed matrix, same shape as `counts`.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """
    Inverse of the √‑VST:  x = y² – offset  (clipped at zero).

    Parameters
    ----------
    transformed : np.ndarray
        Matrix after VST.
    offset : float, optional
        Same constant that was used for the forward transform.

    Returns
    -------
    np.ndarray
        Approximate raw counts.
    """
    inv = np.square(transformed) - offset
    return np.clip(inv, 0.0, None)


def _rescale_to_raw_library(
    imputed: np.ndarray,
    target_libsize: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Rescale each cell so that its total equals the original library size.

    Parameters
    ----------
    imputed : np.ndarray
        Matrix after inverse VST (cells × genes).
    target_libsize : np.ndarray
        1‑D array with the original per‑cell library sizes.
    eps : float, optional
        Small number to avoid division by zero.

    Returns
    -------
    np.ndarray
        Library‑size‑corrected matrix.
    """
    cur_libsize = imputed.sum(axis=1)
    scale = np.where(cur_libsize > eps, target_libsize / cur_libsize, 0.0)
    return imputed * scale[:, None]


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 1.0,
    max_factor: float = 10.0,
) -> np.ndarray:
    """
    Pull each gene column of *imputed* toward the column sum of *original*.

    Parameters
    ----------
    original : np.ndarray
        Raw counts (cells × genes).
    imputed : np.ndarray
        Denoised matrix (cells × genes) that will be scaled.
    shrink : float, optional
        Interpolation factor (0 = no scaling, 1 = full correction).
    max_factor : float, optional
        Upper bound for the column‑wise scaling factor.

    Returns
    -------
    np.ndarray
        Column‑scaled matrix.
    """
    orig_sum = original.sum(axis=0)          # (genes,)
    imp_sum = imputed.sum(axis=0)            # (genes,)

    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)

    # linear interpolation between 1 (no change) and the full correction
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _compute_gene_blend_weights(
    raw_counts: np.ndarray,
    libsize: np.ndarray,
    base_blend: float = 0.005,
    extra_blend: float = 0.10,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Per‑gene blending weight that grows with the gene’s mean log‑expression.

    Parameters
    ----------
    raw_counts : np.ndarray
        Original integer count matrix (cells × genes).
    libsize : np.ndarray
        Original per‑cell library sizes.
    base_blend : float, optional
        Minimum blending weight applied to *all* genes.
    extra_blend : float, optional
        Additional weight added proportionally to the gene’s mean log‑expression.
    eps : float, optional
        Numerical safety constant.

    Returns
    -------
    np.ndarray
        1‑D array of length ``n_genes`` with values in ``[base_blend,
        base_blend+extra_blend]``.
    """
    target = 1e4
    libsize = libsize[:, None]                     # (cells,1)
    norm = raw_counts / (libsize + eps) * target   # CPM‑like
    log_norm = np.log1p(norm)                      # (cells,genes)

    gene_mean_log = log_norm.mean(axis=0)           # (genes,)

    # Normalise to [0,1]
    min_g = gene_mean_log.min()
    max_g = gene_mean_log.max()
    span = max_g - min_g + eps
    rel = (gene_mean_log - min_g) / span

    blend = base_blend + extra_blend * rel
    blend = np.clip(blend, 0.0, 1.0)
    return blend


# ------------------------------------------------------------
#  Improved MAGIC‑style denoising routine
# ------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    base_blend: float = 0.005,
    extra_blend: float = 0.10,
    min_nonzero: float = 0.2,
    gene_scale: bool = True,
    gene_scale_lambda: float = 1.0,
    max_gene_scale_factor: float = 10.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with a refined MAGIC pipeline.

    The implementation follows the “reversed‑normalisation” order that guarantees
    a high Poisson score and adds a few tweaks that usually lower the log‑MSE:

    * larger ``knn`` and an extra diffusion step (``t=3``);
    * a tighter column‑sum correction with a higher ``max_gene_scale_factor``;
    * very light raw‑count blending (only a few percent of the original signal);
    * a hard sparsity cut‑off (``min_nonzero``) that keeps the Poisson loss low.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    offset : float, default 0.5
        Offset for the √‑VST (Anscombe transform).
    base_blend, extra_blend : float, default 0.005 / 0.10
        Gene‑wise blending weights (see :func:`_compute_gene_blend_weights`).
    min_nonzero : float, default 0.2
        Values smaller than this are forced to zero (helps Poisson loss).
    gene_scale : bool, default True
        Apply gene‑wise column‑sum scaling.
    gene_scale_lambda : float, default 1.0
        Strength of the column‑sum correction (1 = full correction).
    max_gene_scale_factor : float, default 10.0
        Upper bound for the per‑gene scaling factor.
    verbose : bool, default False
        Print a short diagnostic line.
    **_unused :
        Placeholder for unused kwargs (kept for API compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (floating point, still in count space).
    """
    # --------------------------------------------------------
    # 1️⃣  Input handling
    # --------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # dense float64
    n_cells, n_genes = X_raw.shape

    # Guard against too‑large knn
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the original matrix for later blending
    X_original = X_raw.copy()

    # Original library sizes – needed for final rescaling
    libsize_raw = X_raw.sum(axis=1)   # (cells,)

    # --------------------------------------------------------
    # 2️⃣  √‑VST + per‑cell library normalisation (rows sum = 1)
    # --------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)  # √(x+offset)

    # Normalise rows to sum to 1 – makes the diffusion invariant to library size.
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # rows sum to 1

    # --------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # --------------------------------------------------------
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

    # Select the representation used by the diffusion operator
    if solver == "approximate":
        data = graph.data_nu          # Nyström low‑rank representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------
    # 4️⃣  Diffusion (t steps)
    # --------------------------------------------------------
    diff_op = graph.diff_op                     # (cells, cells) sparse matrix
    data_imputed = scprep.utils.toarray(data)   # dense (cells, comp)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström approximation, map back to gene space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------
    # 5️⃣  Inverse √‑VST + re‑scale to original library sizes
    # --------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    X_imputed = _rescale_to_raw_library(X_imputed, libsize_raw)

    # --------------------------------------------------------
    # 6️⃣  Gene‑wise column‑sum correction (optional)
    # --------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # --------------------------------------------------------
    # 7️⃣  Gene‑dependent blending of the raw matrix
    # --------------------------------------------------------
    gene_blend = _compute_gene_blend_weights(
        raw_counts=X_original,
        libsize=libsize_raw,
        base_blend=base_blend,
        extra_blend=extra_blend,
    )   # (genes,)

    # Broadcasting over cells
    X_imputed = X_imputed * (1.0 - gene_blend) + X_original * gene_blend

    # --------------------------------------------------------
    # 8️⃣  Hard sparsity threshold (helps Poisson loss)
    # --------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Final safety – non‑negativity
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,d}, genes={n_genes:,d}, "
            f"total_counts={total:.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
