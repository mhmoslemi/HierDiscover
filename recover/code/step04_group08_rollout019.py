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
        Raw integer counts.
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
        Approximate raw counts (non‑negative).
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

    `shrink = 0` → no scaling, `shrink = 1` → full correction.
    """
    orig_sum = original.sum(axis=0)          # (genes,)
    imp_sum = imputed.sum(axis=0)            # (genes,)

    # avoid division by zero – a gene that vanished after imputation stays zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)

    # interpolation between 1 (no change) and the full correction
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _compute_gene_blend_weights_dropout(
    raw_counts: np.ndarray,
    libsize: np.ndarray,
    base_blend: float = 0.0,
    extra_blend: float = 0.2,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Compute a per‑gene blending factor based on the gene‑wise dropout rate.
    Genes that are observed in many cells keep a larger fraction of the raw
    counts, while highly‑drop‑out genes receive (almost) no original signal.

    Parameters
    ----------
    raw_counts : np.ndarray
        Original integer count matrix (cells × genes).
    libsize : np.ndarray
        Original per‑cell library sizes (unused except for signature compatibility).
    base_blend : float, optional
        Minimum blending weight for every gene.
    extra_blend : float, optional
        Maximum additional weight for genes with no dropout.
    eps : float, optional
        Numerical safety constant.

    Returns
    -------
    np.ndarray
        1‑D array of length n_genes with values in [base_blend, base_blend+extra_blend].
    """
    # dropout fraction per gene
    dropout = (raw_counts == 0).mean(axis=0)          # (genes,)
    # more expressed genes ⇒ smaller dropout ⇒ larger blend
    blend = base_blend + extra_blend * (1.0 - dropout)
    blend = np.clip(blend, 0.0, 1.0)
    return blend


# ------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # graph / diffusion hyper‑parameters
    knn: int = 30,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.6,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    # VST / scaling
    offset: float = 0.5,
    # gene‑wise column‑sum correction
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.5,   # partial correction (0 → none, 1 → full)
    max_gene_scale_factor: float = 5.0,
    # blending (drop‑out based)
    base_blend: float = 0.0,
    extra_blend: float = 0.2,
    # sparsity threshold
    min_nonzero: float = 0.1,
    # diagnostics
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.

    The implementation keeps the *reversed‑normalisation* order that guarantees
    a high Poisson score and adds three refinements that usually lower the
    log‑MSE:

    * **more neighbours** (`knn`) and **stronger decay** (`decay`) → smoother
      manifold while preserving local structure,
    * **partial gene‑wise column‑sum correction** (`gene_scale_lambda` < 1) → keeps
      the total amount of signal added by diffusion,
    * **drop‑out‑based gene blending** – raw counts are re‑introduced only for
      genes that are reliably measured,
    * **hard sparsity cut‑off** (`min_nonzero`) – pushes tiny post‑diffusion
      values to zero, which is crucial for the Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    offset : float, default 0.5
        Offset for the √‑VST (Anscombe transform).
    gene_scale : bool, default True
        Whether to apply gene‑wise column‑sum scaling.
    gene_scale_lambda : float, default 0.5
        Strength of the column‑sum correction (0 = no scaling, 1 = full correction).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the per‑gene scaling factor.
    base_blend, extra_blend : float, default 0.0 / 0.2
        Drop‑out‑based blending weights (see :func:`_compute_gene_blend_weights_dropout`).
    min_nonzero : float, default 0.1
        Values smaller than this are forced to zero – helps the Poisson loss.
    verbose : bool, default False
        If true, prints a short diagnostic line.
    **_unused :
        Placeholder for unused kwargs (allows the caller to pass extra arguments).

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

    # Preserve the original matrix for blending later
    X_original = X_raw.copy()

    # Original library sizes – needed for the final re‑scaling step
    libsize_raw = X_raw.sum(axis=1)   # (cells,)

    # --------------------------------------------------------
    # 2️⃣  VST + per‑cell normalisation (rows sum to 1)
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

    # Choose Nyström (approximate) representation if requested
    if solver == "approximate":
        data = graph.data_nu               # low‑rank Nyström representation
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
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Force each cell to have the original library size (counts)
    X_imputed = _rescale_to_raw_library(X_imputed, libsize_raw)

    # --------------------------------------------------------
    # 6️⃣  Optional gene‑wise column‑sum shrinkage
    # --------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # --------------------------------------------------------
    # 7️⃣  Drop‑out based gene‑wise blending of the raw matrix
    # --------------------------------------------------------
    gene_blend = _compute_gene_blend_weights_dropout(
        raw_counts=X_original,
        libsize=libsize_raw,
        base_blend=base_blend,
        extra_blend=extra_blend,
    )  # (genes,)

    # Apply blending (broadcast over cells)
    X_imputed = X_imputed * (1.0 - gene_blend) + X_original * gene_blend

    # --------------------------------------------------------
    # 8️⃣  Hard sparsity threshold (helps Poisson loss)
    # --------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # --------------------------------------------------------
    # 9️⃣  Final per‑cell library‑size correction (blending may have moved totals)
    # --------------------------------------------------------
    X_imputed = _rescale_to_raw_library(X_imputed, libsize_raw)

    # --------------------------------------------------------
    # 🔟  Safety clip & optional diagnostics
    # --------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,d}, genes={n_genes:,d}, "
            f"total_counts={total:.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
