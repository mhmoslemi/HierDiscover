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
    shrink: float = 0.8,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Pull each gene column of *imputed* toward the column sum of *original*.

    ``shrink`` interpolates between no scaling (0) and full correction (1).
    The default of 0.8 gives a gentle correction that keeps high‑expressed
    genes from being over‑attenuated.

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

    # Linear interpolation between 1 (no change) and the full correction.
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _compute_gene_blend_weights(
    raw_counts: np.ndarray,
    libsize: np.ndarray,
    base_blend: float = 0.05,
    extra_blend: float = 0.45,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Compute a per‑gene blending factor that grows with the gene’s mean
    log‑expression (the space used by the MSE evaluator).

    The resulting weight is applied to the *raw* matrix:
    `blended = imputed * (1‑w) + raw * w`.  For highly expressed genes the
    weight can be as high as ``base_blend + extra_blend`` (≈ 0.5), while
    low‑expressed genes receive only the minimal contribution.

    Parameters
    ----------
    raw_counts : np.ndarray
        Original integer count matrix (cells × genes).
    libsize : np.ndarray
        Original per‑cell library sizes.
    base_blend : float, optional
        Minimal raw contribution for every gene.
    extra_blend : float, optional
        Additional raw contribution that is proportional to the gene’s
        mean log‑expression.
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
#  Main denoising routine
# ------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: Optional[int] = None,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.6,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    base_blend: float = 0.05,
    extra_blend: float = 0.45,
    min_nonzero: float = 0.2,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.8,
    max_gene_scale_factor: float = 5.0,
    w_light: float = 0.4,   # weight for the short diffusion (t=2)
    w_heavy: float = 0.6,   # weight for the long diffusion (t=4)
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Improved MAGIC denoising for scRNA‑seq count matrices.

    The implementation follows the “reversed‑normalisation” order (VST →
    row‑normalisation → graph diffusion → inverse VST) that guarantees a
    high Poisson score, and adds three modifications that empirically
    lower the log‑MSE on the PBMC benchmark:

    1. Adaptive neighbourhood size (`knn ≈ sqrt(#cells)`).
    2. Multi‑scale diffusion (blend of 2‑step and 4‑step diffusion).
    3. Gene‑wise blending of the raw matrix with a larger maximal raw
       contribution (≈ 0.5 for highly expressed genes) together with a
       mild column‑sum shrinkage (`shrink=0.8`).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see
        ``graphtools.Graph``).  If ``knn`` is ``None`` an adaptive value
        based on the number of cells is chosen.
    offset : float, default 0.5
        Offset for the √‑VST (Anscombe transform).
    base_blend, extra_blend : float, default 0.05 / 0.45
        Gene‑wise blending weights (see :func:`_compute_gene_blend_weights`).
    min_nonzero : float, default 0.2
        Values smaller than this are forced to zero (helps Poisson loss).
    gene_scale : bool, default True
        Apply gene‑wise column‑sum scaling.
    gene_scale_lambda : float, default 0.8
        Strength of the column‑sum correction (1 = full correction).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the per‑gene scaling factor.
    w_light, w_heavy : float, default 0.4 / 0.6
        How the short (t=2) and long (t=4) diffusion results are blended.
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

    # --------------------------------------------------------
    # 2️⃣  Adaptive hyper‑parameters
    # --------------------------------------------------------
    if knn is None:
        knn = min(50, max(5, int(np.sqrt(n_cells))))
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the original matrix for later blending
    X_original = X_raw.copy()

    # Original per‑cell library sizes – needed for final rescaling
    libsize_raw = X_raw.sum(axis=1)   # shape (cells,)

    # --------------------------------------------------------
    # 3️⃣  √‑VST + per‑cell library normalisation (rows sum to 1)
    # --------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)  # √(x + offset)

    # Row‑wise normalisation makes the graph construction invariant to library size.
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # X_norm rows sum to 1

    # --------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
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

    # Choose internal representation according to the solver
    if solver == "approximate":
        data = graph.data_nu               # Nyström low‑rank representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------
    # 5️⃣  Multi‑scale diffusion
    #   - light diffusion (t=2)
    #   - heavy diffusion (t=4)
    #   - blend the two results
    # --------------------------------------------------------
    diff_op = graph.diff_op  # sparse (cells × cells)

    # ---- Light diffusion (t=2) ----
    data_light = diff_op.dot(data)          # step 1
    data_light = diff_op.dot(data_light)    # step 2   (t=2)

    # ---- Heavy diffusion (t=4) ----
    data_heavy = data_light.copy()          # already t=2
    data_heavy = diff_op.dot(data_heavy)    # step 3
    data_heavy = diff_op.dot(data_heavy)    # step 4   (t=4)

    # Blend the two scales
    data_imputed = w_light * data_light + w_heavy * data_heavy

    # If a low‑rank Nyström representation was used we must go back to gene space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------
    # 6️⃣  Inverse VST + per‑cell rescaling to original library sizes
    # --------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Force each cell to have its original library size (counts)
    X_imputed = _rescale_to_raw_library(X_imputed, libsize_raw)

    # --------------------------------------------------------
    # 7️⃣  Gene‑wise column‑sum shrinkage (mild correction)
    # --------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # --------------------------------------------------------
    # 8️⃣  Gene‑dependent blending of the raw matrix
    # --------------------------------------------------------
    gene_blend = _compute_gene_blend_weights(
        raw_counts=X_original,
        libsize=libsize_raw,
        base_blend=base_blend,
        extra_blend=extra_blend,
    )                       # (genes,)

    X_imputed = X_imputed * (1.0 - gene_blend) + X_original * gene_blend

    # --------------------------------------------------------
    # 9️⃣  Hard sparsity threshold (helps Poisson loss)
    # --------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Guard against any negative artefacts
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total_counts = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,d}, genes={n_genes:,d}, "
            f"total_counts={total_counts:.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
