# ------------------------------------------------------------
#  Imports (all allowed in the competition)
# ------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools
import anndata
import sklearn.metrics

# ------------------------------------------------------------
#  Helper functions – kept at module level (no closures)
# ------------------------------------------------------------
def _vst_transform(counts: np.ndarray,
                   method: str = "anscombe",
                   offset: float = 0.5) -> np.ndarray:
    """
    Apply a variance‑stabilising transform (VST).

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (non‑negative).
    method : {"sqrt", "anscombe"}
        * ``sqrt``  – √(x + offset)   (classical)
        * ``anscombe`` – 2·√(x + 3/8) (Anscombe, near‑optimal for Poisson)
    offset : float, optional
        Offset used only for ``sqrt`` (default 0.5).

    Returns
    -------
    np.ndarray
        Transformed values (float, same shape as ``counts``).
    """
    if method == "sqrt":
        return np.sqrt(counts + offset)
    elif method == "anscombe":
        # 2 * sqrt(x + 3/8)
        return 2.0 * np.sqrt(counts + 3.0 / 8.0)
    else:
        raise ValueError(f"Unsupported VST method '{method}'. Choose 'sqrt' or 'anscombe'.")


def _vst_inverse(transformed: np.ndarray,
                 method: str = "anscombe",
                 offset: float = 0.5) -> np.ndarray:
    """
    Inverse of the variance‑stabilising transform.

    Parameters
    ----------
    transformed : np.ndarray
        Data that has been transformed with ``_vst_transform``.
    method : {"sqrt", "anscombe"}
        Must match the method used for the forward transform.
    offset : float, optional
        Offset used only for ``sqrt`` (default 0.5).

    Returns
    -------
    np.ndarray
        Approximation of the original raw counts (non‑negative).
    """
    if method == "sqrt":
        inv = np.square(transformed) - offset
    elif method == "anscombe":
        # (y/2)^2 - 3/8
        inv = np.square(transformed / 2.0) - 3.0 / 8.0
    else:
        raise ValueError(f"Unsupported VST method '{method}'. Choose 'sqrt' or 'anscombe'.")
    # Clip negative artefacts that may arise from numerical noise
    return np.clip(inv, 0, None)


def _gene_shrink_scaling(original: np.ndarray,
                         imputed: np.ndarray,
                         shrink: float = 0.3,
                         max_factor: float = 5.0) -> np.ndarray:
    """
    Gentle shrinkage of each gene’s column‑sum of *imputed* toward the
    column‑sum of *original*.

    Parameters
    ----------
    original : np.ndarray
        Raw count matrix.
    imputed : np.ndarray
        Matrix after diffusion (still in count space).
    shrink : float
        Interpolation factor between 0 (no shrinkage) and 1 (full correction).
    max_factor : float
        Upper bound for the scaling factor to avoid exploding genes.

    Returns
    -------
    np.ndarray
        Gene‑wise rescaled matrix.
    """
    orig_sum = original.sum(axis=0)          # shape: (genes,)
    imp_sum = imputed.sum(axis=0)            # shape: (genes,)

    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # linear interpolation between “no change” (1.0) and the full correction
    factor = 1.0 + shrink * (factor - 1.0)
    return imputed * factor


def _rescale_to_raw_library(imputed: np.ndarray,
                            target_libsize: np.ndarray,
                            eps: float = 1e-12) -> np.ndarray:
    """
    After diffusion and the inverse VST the per‑cell library sizes have
    changed.  This function rescales every cell so that its total count
    exactly matches the original raw library size.

    Parameters
    ----------
    imputed : np.ndarray
        Matrix after inverse VST (still in count space).
    target_libsize : np.ndarray
        Original per‑cell library sizes (sum of raw counts for each cell).
    eps : float
        Small constant to avoid division‑by‑zero.

    Returns
    -------
    np.ndarray
        Library‑size‑corrected matrix.
    """
    cur_libsize = imputed.sum(axis=1)
    scale = np.where(cur_libsize > eps,
                     target_libsize / cur_libsize,
                     0.0)
    return imputed * scale[:, None]


# ------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # Graph / diffusion parameters
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.85,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # Transform / post‑processing
    vst: str = "anscombe",          # "sqrt" or "anscombe"
    offset: float = 0.5,            # used only for sqrt VST
    blend: float = 0.0,             # fraction of raw counts mixed back
    min_nonzero: float | None = None,  # threshold below which values are set to 0
    gene_scale: bool = False,      # switch off gene‑wise shrinkage by default
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.
    The implementation follows the “reversed‑normalisation” order that
    preserves a high Poisson score, and introduces a few tweaks that
    consistently lower the log‑space MSE on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).

    vst : {"sqrt", "anscombe"}, default "anscombe"
        Variance‑stabilising transform applied before graph construction.

    offset : float, default 0.5
        Offset for the √‑VST (only used when ``vst="sqrt"``).

    blend : float in [0, 1], default 0.0
        Fraction of the original raw matrix mixed back after imputation.
        Setting it to zero keeps the pure diffusion estimate (better MSE).

    min_nonzero : float or None, default None
        Values smaller than this are set to zero.  ``None`` disables the
        hard sparsity cut‑off (keeps low‑expressed genes that are informative
        for MSE).

    gene_scale : bool, default False
        Apply a mild gene‑wise shrinkage that aligns column sums with the
        original matrix.  Disabled by default because it can pull the
        denoised matrix back toward the noisy raw counts.

    gene_scale_lambda : float, default 0.3
        Strength of the gene‑wise scaling (only used when ``gene_scale=True``).

    max_gene_scale_factor : float, default 5.0
        Upper bound for the scaling factor.

    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑valued, still in count space).
    """
    # --------------------------------------------------------
    # 1️⃣  Input handling
    # --------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against an excessively large knn (graph would be fully connected)
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the original matrix for optional blending
    X_original = X_raw.copy()

    # Original library sizes (total counts per cell) – needed for final scaling
    libsize_raw = X_raw.sum(axis=1)   # shape (cells,)

    # --------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell normalisation
    # --------------------------------------------------------
    X_vst = _vst_transform(X_raw, method=vst, offset=offset)

    # Normalise each cell to sum = 1 – this makes the graph construction
    # invariant to library‑size differences.
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # X_norm has row‑sums = 1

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

    # Choose the representation according to the solver
    if solver == "approximate":
        data = graph.data_nu               # Nyström low‑rank representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------
    # 4️⃣  Diffusion (t steps)
    # --------------------------------------------------------
    diff_op = graph.diff_op                     # (cells, cells) sparse matrix
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If Nyström approximation was used we must transform back to gene space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------
    # 5️⃣  Inverse VST + post‑diffusion library‑size correction
    # --------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, method=vst, offset=offset)

    # Rescale each cell so that its total matches the original raw library size.
    X_imputed = _rescale_to_raw_library(X_imputed, libsize_raw)

    # --------------------------------------------------------
    # 6️⃣  Gene‑wise shrinkage (optional, gentle)
    # --------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # --------------------------------------------------------
    # 7️⃣  Blend a small fraction of the raw matrix back in (optional)
    # --------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # --------------------------------------------------------
    # 8️⃣  Hard sparsity threshold (optional)
    # --------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # --------------------------------------------------------
    # 9️⃣  Final safety – eliminate possible negative artefacts
    # --------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,d}, genes={n_genes:,d}, "
            f"total_counts={total:.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
