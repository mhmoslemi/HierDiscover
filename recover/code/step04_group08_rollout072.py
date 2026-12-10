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
#  Helper functions – kept at module level (no closures)
# ------------------------------------------------------------

def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """
    Square‑root variance‑stabilising transform √(x + offset).

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (float64 is expected).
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
    Inverse of the √‑VST: x = y² – offset (clipped at zero).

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
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Pull each gene column of *imputed* toward the column sum of *original*.
    When ``shrink == 1`` the column sums become exactly the original ones
    (subject to ``max_factor`` clipping).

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
    base_blend: float = 0.02,
    extra_blend: float = 0.28,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Compute a per‑gene blending factor that is larger for highly expressed
    genes.  The idea is to keep a larger fraction of the original (already
    reliable) signal for those genes while still denoising the low‑expressed
    ones.

    Parameters
    ----------
    raw_counts : np.ndarray
        Original integer count matrix (cells × genes).
    libsize : np.ndarray
        Original per‑cell library sizes.
    base_blend : float, optional
        Minimum blending weight applied to *all* genes (default 0.02).
    extra_blend : float, optional
        Additional weight added proportionally to the gene’s mean log‑expression.
        The maximal blend is ``base_blend + extra_blend`` (default 0.30).
    eps : float, optional
        Numerical safety constant.

    Returns
    -------
    np.ndarray
        1‑D array of length ``n_genes`` with values in ``[base_blend,
        base_blend+extra_blend]``.
    """
    # log‑normalise the raw counts in the same way the MSE evaluator does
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
#  Main denoising routine
# ------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 80,
    solver: str = "exact",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    transform: str = "sqrt",                # "sqrt" (default) or "log"
    base_blend: float = 0.0,
    extra_blend: float = 0.0,
    min_nonzero: float = 0.2,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.5,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‐style
    pipeline.

    The implementation follows the “reversed‑normalisation” order that
    guarantees a high Poisson score and introduces several tunable
    refinements that usually lower the log‑MSE:

    * **More neighbours (knn)** and **extra diffusion step (t)** – smoother
      imputation.
    * **Higher PCA dimensionality (n_pca)** – retains more biological signal.
    * **Exact diffusion solver** (default) – no Nyström approximation.
    * **Partial gene‑wise column‑sum correction** (`gene_scale_lambda=0.5`)
      – prevents over‑correction of column sums.
    * **No raw‑count blending** by default (both ``base_blend`` and
      ``extra_blend`` are zero).  The small ``min_nonzero`` threshold still
      forces spurious tiny values back to zero, which keeps the Poisson loss
      low.
    * **Optional log1p transform** (`transform="log"`).  The default
      square‑root VST remains the safest choice for Poisson‑distributed
      data, but ``log`` can be selected if desired.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    offset : float, default 0.5
        Offset for the √‑VST (Anscombe transform). Ignored when ``transform="log"``.
    transform : {"sqrt", "log"}, default "sqrt"
        Which variance‑stabilising transform to apply before graph construction.
    base_blend, extra_blend : float, default 0.0
        Gene‑wise blending weights (see :func:`_compute_gene_blend_weights`).
    min_nonzero : float, default 0.2
        Values smaller than this are forced to zero (helps Poisson loss).
    gene_scale : bool, default True
        Apply gene‑wise column‑sum scaling.
    gene_scale_lambda : float, default 0.5
        Strength of the column‑sum correction (0 = no correction,
        1 = full correction).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the per‑gene scaling factor.
    verbose : bool, default False
        Print a short diagnostic line.
    **_unused :
        Placeholder for unused kwargs.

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
        knn_max = knn * 3

    # Original library sizes – needed for the final re‑scaling step
    libsize_raw = X_raw.sum(axis=1)   # (cells,)

    # Keep a copy of the original matrix for optional blending
    X_original = X_raw.copy()

    # --------------------------------------------------------
    # 2️⃣  Transform + per‑cell normalisation (rows sum to 1)
    # --------------------------------------------------------
    if transform == "sqrt":
        # √‑VST first, then row‑normalise (library‑size normalisation)
        X_trans = _vst_transform(X_raw, offset=offset)               # √(x+offset)
        X_norm, _ = scprep.normalize.library_size_normalize(
            X_trans, rescale=1.0, return_library_size=True
        )   # rows sum to 1
    elif transform == "log":
        # Normalise raw counts to fractions, then log1p
        X_frac, _ = scprep.normalize.library_size_normalize(
            X_raw, rescale=1.0, return_library_size=True
        )   # rows sum to 1 (fractions)
        X_norm = np.log1p(X_frac)                                    # log‑transform
    else:
        raise ValueError(f'Unsupported transform "{transform}". Use "sqrt" or "log".')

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
        data = scprep.utils.toarray_or_spmatrix(graph.data)  # full low‑dim embedding

    # --------------------------------------------------------
    # 4️⃣  Diffusion (t steps)
    # --------------------------------------------------------
    diff_op = graph.diff_op                     # (cells, cells) sparse matrix
    data_imputed = scprep.utils.toarray(data)   # dense (cells, comp)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # Transform back to gene space if Nyström was used
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------
    # 5️⃣  Inverse transform + per‑cell re‑scaling to raw library sizes
    # --------------------------------------------------------
    if transform == "sqrt":
        X_imputed = _vst_inverse(data_imputed, offset=offset)
    else:  # "log"
        X_imputed = np.expm1(data_imputed)      # reverse log1p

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
    # 7️⃣  Optional gene‑dependent blending of the raw matrix
    # --------------------------------------------------------
    if (base_blend > 0.0) or (extra_blend > 0.0):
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
