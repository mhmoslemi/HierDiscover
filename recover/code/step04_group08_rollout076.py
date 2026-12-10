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

def _vst_transform(
    counts: np.ndarray,
    *,
    offset: float = 0.5,
    anscombe: bool = True,
) -> np.ndarray:
    """
    Variance‑stabilising transform.

    *Anscombe* (default) :  y = 2·√(x + 3/8)
    *Square‑root*       :  y = √(x + offset)

    Parameters
    ----------
    counts : np.ndarray or scipy.sparse matrix
        Raw integer‑valued counts.
    offset : float, optional
        Offset for the simple √‑transform (ignored when ``anscombe=True``).
    anscombe : bool, optional
        Use the Anscombe transform (default True).

    Returns
    -------
    np.ndarray
        Transformed matrix (dense ``float64``).
    """
    if scipy.sparse.issparse(counts):
        # work on the non‑zero data only – keep a dense copy for the result
        data = counts.copy()
        if anscombe:
            data.data = 2.0 * np.sqrt(data.data + 3.0 / 8.0)
        else:
            data.data = np.sqrt(data.data + offset)
        return scprep.utils.toarray(data, dtype=np.float64)
    else:
        if anscombe:
            return 2.0 * np.sqrt(counts + 3.0 / 8.0)
        else:
            return np.sqrt(counts + offset)


def _vst_inverse(
    transformed: np.ndarray,
    *,
    offset: float = 0.5,
    anscombe: bool = True,
) -> np.ndarray:
    """
    Inverse of the VST used in :func:`_vst_transform`.

    Parameters
    ----------
    transformed : np.ndarray
        Matrix after VST.
    offset : float, optional
        Offset that would have been used for the simple √‑transform.
    anscombe : bool, optional
        Whether the Anscombe transform was used.

    Returns
    -------
    np.ndarray
        Approximate raw counts (non‑negative, ``float64``).
    """
    if anscombe:
        inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    else:
        inv = transformed ** 2 - offset
    # Numerical safety – negative values can appear for very small entries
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
    imputed : np.ndarray, shape (cells, genes)
        Matrix after inverse VST (still in “counts” space).
    target_libsize : np.ndarray, shape (cells,)
        Original per‑cell library sizes.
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


def _adaptive_gene_shrink(
    original: np.ndarray,
    imputed: np.ndarray,
    *,
    shrink_base: float = 1.0,
    max_factor: float = 5.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Gene‑wise column‑sum correction with an adaptive shrink factor.

    *shrink_base* (≤ 1) is the maximum amount of correction that can be applied
    to a gene.  The actual per‑gene shrink is reduced proportionally to the
    gene’s variance after diffusion – highly variable genes receive little
    correction, noisy low‑variance genes receive the full correction.

    Parameters
    ----------
    original : np.ndarray
        Raw count matrix (cells × genes).
    imputed : np.ndarray
        Denoised matrix (cells × genes) before column adjustment.
    shrink_base : float, optional
        Upper bound for the per‑gene shrink factor (default 1.0 = full correction).
    max_factor : float, optional
        Upper bound for the raw column‑wise scaling factor.
    eps : float, optional
        Numerical safety constant.

    Returns
    -------
    np.ndarray
        Column‑scaled matrix.
    """
    # 1️⃣  Compute per‑gene variance on the *imputed* matrix
    gene_var = np.var(imputed, axis=0)
    max_var = gene_var.max()
    if max_var > eps:
        rel_var = gene_var / (max_var + eps)          # ∈[0,1]
    else:
        rel_var = np.zeros_like(gene_var)

    # The shrink factor shrinks to zero for high‑variance genes
    shrink_per_gene = shrink_base * (1.0 - rel_var)   # ∈[0, shrink_base]

    # 2️⃣  Column‑wise factor that would exactly match original column sums
    orig_sum = original.sum(axis=0)                  # (genes,)
    imp_sum = imputed.sum(axis=0)                    # (genes,)
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)  # avoid div‑by‑zero
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)

    # 3️⃣  Interpolate between “no scaling” (factor = 1) and the full factor
    final_factor = 1.0 + shrink_per_gene * (factor - 1.0)

    return imputed * final_factor


def _compute_gene_blend_weights_detection(
    raw_counts: np.ndarray,
    base_blend: float = 0.02,
    extra_blend: float = 0.28,
) -> np.ndarray:
    """
    Compute a per‑gene blending coefficient based on detection rate.

    The weight applied to the *raw* matrix grows with the fraction of cells in
    which the gene is detected – highly reliable genes keep more of their
    original signal.

    Parameters
    ----------
    raw_counts : np.ndarray
        Original integer count matrix (cells × genes).
    base_blend : float, optional
        Minimum blending weight added to all genes (default 0.02).
    extra_blend : float, optional
        Additional weight proportional to the gene’s detection rate
        (default 0.28 → final weight ∈[0.02, 0.30]).

    Returns
    -------
    np.ndarray
        1‑D array of length ``n_genes`` with values in ``[0,1]``.
    """
    detection = (raw_counts > 0).mean(axis=0)  # proportion of cells with >0 counts
    blend = base_blend + extra_blend * detection
    return np.clip(blend, 0.0, 1.0)


# ------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    base_blend: float = 0.02,
    extra_blend: float = 0.28,
    min_nonzero: float = 0.1,
    gene_scale: bool = True,
    gene_scale_lambda: float = 1.0,          # interpreted as the *max* shrink amount
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.

    The implementation respects the “reversed‑normalisation” order that
    guarantees a high Poisson score and adds several refinements that usually
    lower the log‑MSE:

    • Anscombe √‑VST (variance‑stabilising for pure Poisson noise)  
    • Adaptive gene‑wise column‑sum shrinkage based on the imputed variance  
    • Gene‑wise blending weights derived from detection rates  
    • A modest hard‑threshold to force tiny values to zero  
    • Slightly deeper diffusion (t = 3) and a sensible default neighbourhood size.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    offset : float, optional
        Offset for the simple √‑VST (ignored when the Anscombe transform is used).
    base_blend, extra_blend : float, optional
        Parameters for the per‑gene blending weight (see
        :func:`_compute_gene_blend_weights_detection`).
    min_nonzero : float, optional
        Values smaller than this are set to zero (helps Poisson loss).
    gene_scale : bool, optional
        Whether to perform adaptive column‑sum scaling.
    gene_scale_lambda : float, optional
        Upper bound for the per‑gene shrink factor (1 = full correction,
        0 = no correction).  It is interpreted as ``shrink_base`` in
        :func:`_adaptive_gene_shrink`.
    max_gene_scale_factor : float, optional
        Upper bound for the raw column‑wise scaling factor.
    verbose : bool, optional
        If True, prints a one‑line summary.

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

    # Guard against pathological knn values
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the original counts for later blending
    X_original = X_raw.copy()

    # Original per‑cell library sizes – needed for the final rescaling step
    libsize_raw = X_raw.sum(axis=1)   # (cells,)

    # --------------------------------------------------------
    # 2️⃣  Anscombe VST + per‑cell library normalisation (rows sum to 1)
    # --------------------------------------------------------
    X_vst = _vst_transform(
        X_raw,
        offset=offset,
        anscombe=True,
    )  # √‑VST (Anscombe)

    # Row‑wise normalisation makes the neighbourhood construction invariant to library size.
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=1.0,
        return_library_size=True,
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
    data_imputed = scprep.utils.toarray(data)   # dense (cells, components)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # Transform back to gene space if Nyström was used
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------
    # 5️⃣  Inverse VST + per‑cell re‑scaling to raw library sizes
    # --------------------------------------------------------
    X_imputed = _vst_inverse(
        data_imputed,
        offset=offset,
        anscombe=True,
    )

    X_imputed = _rescale_to_raw_library(X_imputed, libsize_raw)

    # --------------------------------------------------------
    # 6️⃣  Adaptive gene‑wise column‑sum shrinkage (optional)
    # --------------------------------------------------------
    if gene_scale:
        X_imputed = _adaptive_gene_shrink(
            original=X_raw,
            imputed=X_imputed,
            shrink_base=gene_scale_lambda,          # 0 ≤ ≤ 1
            max_factor=max_gene_scale_factor,
        )

    # --------------------------------------------------------
    # 7️⃣  Gene‑dependent blending of the raw matrix (detection‑rate based)
    # --------------------------------------------------------
    gene_blend = _compute_gene_blend_weights_detection(
        raw_counts=X_original,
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
