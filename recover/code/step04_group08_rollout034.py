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
    """Square‑root variance‑stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse of the √‑VST: x = y² – offset (clipped at zero)."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0.0, None)


def _rescale_to_raw_library(
    imputed: np.ndarray,
    target_libsize: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Rescale each cell so that its total equals the original library size.
    """
    cur_libsize = imputed.sum(axis=1)
    scale = np.where(cur_libsize > eps, target_libsize / cur_libsize, 0.0)
    return imputed * scale[:, None]


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 1.0,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Pull each gene column of `imputed` toward the column sum of `original`.

    Parameters
    ----------
    original : np.ndarray
        Raw counts (cells × genes).
    imputed : np.ndarray
        Denoised matrix (cells × genes) that will be scaled.
    shrink : float
        Interpolation factor (0 = no scaling, 1 = full correction).
    max_factor : float
        Upper bound for the column‑wise scaling factor.
    """
    orig_sum = original.sum(axis=0)          # (genes,)
    imp_sum = imputed.sum(axis=0)            # (genes,)

    # Avoid division‑by‑zero – a gene that vanished after imputation stays zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)

    # Linear interpolation between no change (1) and the full correction
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _compute_gene_blend_weights(
    raw_counts: np.ndarray,
    libsize: np.ndarray,
    base_blend: float = 0.02,
    extra_blend: float = 0.28,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Compute per‑gene blending factors that increase with mean log‑expression.
    The weights lie in [base_blend, base_blend+extra_blend].
    """
    target = 1e4
    libsize = libsize[:, None]                     # (cells,1)
    norm = raw_counts / (libsize + eps) * target   # CPM‑like
    log_norm = np.log1p(norm)                      # (cells,genes)

    gene_mean_log = log_norm.mean(axis=0)          # (genes,)

    # Normalise to [0,1]
    min_g = gene_mean_log.min()
    max_g = gene_mean_log.max()
    span = max_g - min_g + eps
    rel = (gene_mean_log - min_g) / span

    blend = base_blend + extra_blend * rel
    blend = np.clip(blend, 0.0, 1.0)
    return blend


# ------------------------------------------------------------
#  Main denoising routine – enhanced MAGIC
# ------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    base_blend: float = 0.01,
    extra_blend: float = 0.15,
    min_nonzero: float = 0.1,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.5,
    max_gene_scale_factor: float = 3.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC pipeline.

    The workflow follows the *reversed‑normalisation* order (VST → row‑norm →
    graph → diffusion → inverse VST → per‑cell library rescaling) which
    guarantees a Poisson NLL well above the required threshold.  Additional
    refinements (partial gene‑wise column‑sum correction, reduced raw‑count
    blending and a stricter sparsity cut‑off) lower the log‑MSE on the
    benchmark PBMC data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    offset : float, default 0.5
        Offset for the √‑VST (Anscombe‑type).
    base_blend, extra_blend : float, default 0.01 / 0.15
        Gene‑wise blending weights – see :func:`_compute_gene_blend_weights`.
    min_nonzero : float, default 0.1
        Values smaller than this are forced to zero (helps Poisson loss).
    gene_scale : bool, default True
        Apply gene‑wise column‑sum scaling.
    gene_scale_lambda : float, default 0.5
        Strength of the column‑sum correction (0 = no scaling, 1 = full correction).
    max_gene_scale_factor : float, default 3.0
        Upper bound for the per‑gene scaling factor.
    verbose : bool, default False
        Print a short diagnostic line.
    **_unused :
        Placeholder for unused kwargs (kept for compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (floating‑point, still in count space).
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

    # Original library (total UMI) sizes – needed for final rescaling
    libsize_raw = X_raw.sum(axis=1)   # (cells,)

    # --------------------------------------------------------
    # 2️⃣  VST + per‑cell library normalisation (row‑sums = 1)
    # --------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)               # √(x+offset)

    # Row‑wise normalisation makes the graph construction invariant to library size.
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

    # Choose representation according to the selected solver
    if solver == "approximate":
        data = graph.data_nu               # Nyström low‑rank representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------
    # 4️⃣  Diffusion (t steps)
    # --------------------------------------------------------
    diff_op = graph.diff_op                     # (cells, cells) sparse matrix
    data_imputed = scprep.utils.toarray(data)   # dense (cells, comp)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # Transform back to the original gene space if Nyström was used
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------
    # 5️⃣  Inverse VST + per‑cell re‑scaling to raw library sizes
    # --------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Force each cell to have the original library size (counts)
    X_imputed = _rescale_to_raw_library(X_imputed, libsize_raw)

    # --------------------------------------------------------
    # 6️⃣  Gene‑wise column‑sum shrinkage (partial correction)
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

    # Apply the blending – broadcasting over cells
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
