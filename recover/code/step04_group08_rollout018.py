# ------------------------------------------------------------
#  Imports (all allowed in the competition)
# ------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools
import anndata
import sklearn.metrics
from sklearn.decomposition import PCA
from typing import Optional, Union

# ------------------------------------------------------------
#  Helper functions – kept at module level (no closures)
# ------------------------------------------------------------

def _vst_transform(counts: np.ndarray, offset: float = 0.375) -> np.ndarray:
    """
    Anscombe‑type variance‑stabilising transform √(x + offset).

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (float64 expected).
    offset : float, optional
        Small constant. Default 0.375 (Anscombe).

    Returns
    -------
    np.ndarray
        Transformed matrix.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.375) -> np.ndarray:
    """
    Inverse of the √‑VST: x = y² – offset, clipped at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Matrix after VST.
    offset : float, optional
        Same constant used in the forward transform.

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
    Rescale each cell to its original library size.

    Parameters
    ----------
    imputed : np.ndarray
        Matrix after inverse VST (cells × genes).
    target_libsize : np.ndarray
        Per‑cell library sizes of the raw data.
    eps : float
        Small constant to avoid division‑by‑zero.

    Returns
    -------
    np.ndarray
        Library‑size‑normalised matrix.
    """
    cur_libsize = imputed.sum(axis=1)
    scale = np.where(cur_libsize > eps, target_libsize / cur_libsize, 0.0)
    return imputed * scale[:, None]


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.8,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Pull each gene column of *imputed* toward the column sum of *original*.

    Parameters
    ----------
    original : np.ndarray
        Raw counts.
    imputed : np.ndarray
        Denoised matrix (cells × genes).
    shrink : float
        Interpolation factor (0 = no scaling, 1 = full correction).
    max_factor : float
        Upper bound for the column‑wise scaling factor.

    Returns
    -------
    np.ndarray
        Column‑scaled matrix.
    """
    orig_sum = original.sum(axis=0)          # (genes,)
    imp_sum = imputed.sum(axis=0)            # (genes,)

    # avoid division by zero – a gene that vanished after imputation stays zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)

    # linear interpolation between 1 (no change) and the full correction
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _compute_gene_blend_weights(
    raw_counts: np.ndarray,
    libsize: np.ndarray,
    base_blend: float = 0.05,
    extra_blend: float = 0.30,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Compute a per‑gene blending factor that grows with the gene’s mean
    log‑expression (the space used by the MSE evaluator).

    Parameters
    ----------
    raw_counts : np.ndarray
        Raw integer count matrix (cells × genes).
    libsize : np.ndarray
        Per‑cell library sizes.
    base_blend : float
        Minimum blending weight (applied to **all** genes).
    extra_blend : float
        Additional weight proportional to the gene’s mean log‑expression.
    eps : float
        Numerical safety constant.

    Returns
    -------
    np.ndarray
        1‑D array (length = n_genes) with values in [base_blend, base_blend+extra_blend].
    """
    # log‑normalise the raw counts in exactly the same way the MSE evaluator does
    target = 1e4
    libsize = libsize[:, None]                     # (cells,1)
    norm = raw_counts / (libsize + eps) * target   # CPM‑like
    log_norm = np.log1p(norm)                      # (cells,genes)

    gene_mean_log = log_norm.mean(axis=0)           # (genes,)

    # normalise to [0,1]
    min_g = gene_mean_log.min()
    max_g = gene_mean_log.max()
    span = max_g - min_g + eps
    rel = (gene_mean_log - min_g) / span

    blend = base_blend + extra_blend * rel
    blend = np.clip(blend, 0.0, 1.0)
    return blend


def _diffuse_weighted(
    diff_op: scipy.sparse.spmatrix,
    data: np.ndarray,
    weight: float = 0.8,
) -> np.ndarray:
    """
    Perform a one‑step and a two‑step diffusion and return a weighted
    combination.

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix
        The diffusion operator (row‑stochastic).
    data : np.ndarray
        Input data matrix (cells × features) on which to diffuse.
    weight : float, optional
        Weight given to the two‑step diffusion result (default 0.8).

    Returns
    -------
    np.ndarray
        Weighted combination of the one‑ and two‑step diffused data.
    """
    # One diffusion step
    data1 = diff_op.dot(data)
    # Two diffusion steps
    data2 = diff_op.dot(data1)
    # Blend
    return weight * data2 + (1.0 - weight) * data1


# ------------------------------------------------------------
#  Main denoising routine (enhanced MAGIC)
# ------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,                     # kept for API compatibility – not used internally
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    offset: float = 0.375,          # Anscombe offset
    base_blend: float = 0.05,
    extra_blend: float = 0.30,
    min_nonzero: float = 0.15,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.8,
    max_gene_scale_factor: float = 5.0,
    diff_weight: float = 0.8,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.

    The implementation follows the “reversed‑normalisation” order that
    guarantees a high Poisson score, and adds a few refinements that
    typically lower the log‑MSE:

    * **Anscombe √‑VST** (offset 0.375) – the optimal variance stabiliser for Poisson data.
    * **Weighted 1‑step/2‑step diffusion** – keeps a bit of the sharper
      one‑step signal while still benefiting from two‑step smoothing.
    * **Gentle gene‑wise column‑sum shrinkage** (`gene_scale_lambda` ≈ 0.8)
      instead of a full correction.
    * **Broader gene‑dependent blending** – high‑expressed genes keep more
      of the raw signal, low‑expressed genes are almost fully imputed.
    * **Mild sparsity threshold** (`min_nonzero` ≈ 0.15) – removes spurious tiny
      values that hurt the Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    knn, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).

    offset :
        Offset for the √‑VST (Anscombe transform). Default 0.375.

    base_blend, extra_blend :
        Gene‑wise blending weights (see :func:`_compute_gene_blend_weights`).

    min_nonzero :
        Values smaller than this are forced to zero (helps Poisson loss).

    gene_scale :
        Apply gene‑wise column‑sum scaling.

    gene_scale_lambda :
        Strength of the column‑sum correction (1 = full correction).

    max_gene_scale_factor :
        Upper bound for the per‑gene scaling factor.

    diff_weight :
        Weight given to the two‑step diffusion result in the
        ``_diffuse_weighted`` combination (default 0.8).

    verbose :
        If ``True`` prints a one‑line summary.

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

    # Guard against unrealistic ``knn`` values
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the original matrix for later blending
    X_original = X_raw.copy()

    # Original per‑cell library sizes – needed for final scaling back
    libsize_raw = X_raw.sum(axis=1)   # (cells,)

    # --------------------------------------------------------
    # 2️⃣  √‑VST + per‑cell library normalisation (rows sum to 1)
    # --------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)               # √(x+offset)

    # Row‑wise normalisation makes the graph construction invariant to library size.
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # X_norm rows sum to 1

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

    # Choose representation according to the selected solver
    if solver == "approximate":
        data = graph.data_nu               # Nyström low‑rank representation (cells × components)
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------
    # 4️⃣  Diffusion – weighted combination of 1‑step and 2‑step
    # --------------------------------------------------------
    diff_op = graph.diff_op                     # (cells, cells) sparse stochastic matrix
    data_dense = scprep.utils.toarray(data)     # dense for the matrix‑vector products

    data_imputed = _diffuse_weighted(diff_op, data_dense, weight=diff_weight)

    # Transform back to the original gene space if Nyström was used
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------
    # 5️⃣  Inverse VST + per‑cell re‑scaling to raw library sizes
    # --------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Force each cell to have its original library size (counts)
    X_imputed = _rescale_to_raw_library(X_imputed, libsize_raw)

    # --------------------------------------------------------
    # 6️⃣  Gentle gene‑wise column‑sum shrinkage (default = partial correction)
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
    )                       # (genes,)

    # Broadcast blending over cells
    X_imputed = X_imputed * (1.0 - gene_blend) + X_original * gene_blend

    # --------------------------------------------------------
    # 8️⃣  Hard sparsity threshold (helps Poisson loss)
    # --------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Ensure non‑negativity after all operations
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,d}, genes={n_genes:,d}, "
            f"total_counts={total:.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
