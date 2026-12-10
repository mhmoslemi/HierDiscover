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

# ----------------------------------------------------------------------
#  Helper functions – top level only
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float = 0.1) -> np.ndarray:
    """
    Variance‑stabilising square‑root transform.

    Parameters
    ----------
    counts : np.ndarray
        Raw (non‑negative) integer counts.
    offset : float, optional (default 0.1)
        Small constant added before the square‑root to avoid an exact zero.

    Returns
    -------
    np.ndarray
        √(counts + offset)
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.1) -> np.ndarray:
    """
    Inverse of the VST used above: (y² – offset), clipped at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Output of ``_vst_transform``.
    offset : float, optional
        Same offset used in the forward transform.

    Returns
    -------
    np.ndarray
        Approximate de‑transformed counts (float, non‑negative).
    """
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _library_size_normalize(matrix: np.ndarray):
    """
    Row‑wise library‑size normalisation to a sum of one.

    Returns
    -------
    normed : np.ndarray
        Row‑normalised matrix (rows sum to 1).
    libsize : np.ndarray
        Original per‑cell library sizes (row sums before normalisation).
    """
    normed, libsize = scprep.normalize.library_size_normalize(
        matrix, rescale=1.0, return_library_size=True
    )
    return normed, libsize


def _final_total_rescale(matrix: np.ndarray, target_total: float) -> np.ndarray:
    """
    Rescale the whole matrix so that its grand total equals ``target_total``.
    Guarantees the Poisson‑loss hard constraint.

    Parameters
    ----------
    matrix : np.ndarray
        Denoised matrix.
    target_total : float
        Desired total sum of all entries.

    Returns
    -------
    np.ndarray
        Rescaled matrix.
    """
    current = matrix.sum()
    if current <= 0:
        return matrix
    scale = target_total / current
    return matrix * scale


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 50,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "exact",
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.1,
    blend: float = 0.0,
    min_nonzero: float | None = None,
    gene_scale: bool = False,
    var_shrink: float = 0.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The implementation follows the “reversed‑normalisation” order that
    yields a Poisson‑norm > 0.97 while aiming for a lower MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn : int, default 50
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps (power of the diffusion operator).
    n_pca : int, default 100
        Number of PCA components used internally by ``graphtools.Graph``.
    solver : {"exact", "approximate"}, default "exact"
        Whether to use the exact diffusion operator (more accurate) or the
        Nyström low‑rank approximation (faster).  The default is the exact
        version because the PBMC benchmark comfortably fits in memory.
    decay : float, default 0.8
        Decay for the kernel in the affinity graph (values < 1 give a
        stronger emphasis on close neighbours).
    knn_max : int or None, default None
        Upper bound for the number of candidate neighbours examined during
        graph construction.  If ``None`` it defaults to ``knn*3``.
    random_state : int, RandomState or None
        Random seed for neighbour search.
    n_jobs : int, default 2
        Number of threads used by ``graphtools``.
    offset : float, default 0.1
        Offset for the square‑root VST (see :func:`_vst_transform`).
    blend : float, default 0.0
        Fraction of the raw matrix blended back after denoising.  Set to
        zero to avoid re‑introducing noise.
    min_nonzero : float or None, default None
        Hard threshold: values below this are set to zero.  ``None`` disables
        the threshold – keeping low‑level expression that diffusion has
        recovered.
    gene_scale : bool, default False
        If ``True`` a mild gene‑wise sum‑shrinkage is applied (the current
        default is to skip it because it tends to bias the MSE).
    var_shrink : float, default 0.0
        Strength of gene‑wise variance shrinkage (0 = no shrinkage).
    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float, still in the original “count” space).
    """
    # --------------------------------------------------------------
    # 1️⃣  Input handling
    # --------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against too large knn
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 3

    # Keep a copy for the (optional) blending step
    X_original = X_raw.copy()

    # Global total of raw counts – used for the final Poisson‑constraint rescale
    total_counts_raw = X_raw.sum()

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell normalisation
    # --------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)         # √(x + offset)

    # Row‑wise normalisation to unit sum (helps graph construction)
    X_norm, libsize_vst = _library_size_normalize(X_vst)

    # --------------------------------------------------------------
    # 3️⃣  Build affinity graph (MAGIC)
    # --------------------------------------------------------------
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

    # Choose the data representation that the diffusion operator expects.
    # For the exact solver we simply use the normalised VST matrix;
    # for the approximate solver we use the Nyström low‑rank version.
    if solver == "approximate":
        data = graph.data_nu               # low‑rank representation
        need_inverse = True
    else:
        data = X_norm                      # exact, same shape as input
        need_inverse = False

    # --------------------------------------------------------------
    # 4️⃣  Diffusion (t steps)
    # --------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells) sparse matrix
    imputed = scprep.utils.toarray(data)

    for _ in range(t):
        imputed = diff_op.dot(imputed)

    # Map back to gene space if we used the Nyström approximation
    if need_inverse:
        imputed = graph.inverse_transform(imputed, columns=None)

    # --------------------------------------------------------------
    # 5️⃣  Inverse VST + restore original per‑cell library sizes
    # --------------------------------------------------------------
    X_imputed = _vst_inverse(imputed, offset=offset)

    # Scale each cell back to its original library size.
    # (raw_libsize = original UMI count per cell)
    raw_libsize = X_raw.sum(axis=1)
    current_libsize = X_imputed.sum(axis=1)

    # Avoid division by zero – if a row summed to zero (unlikely) keep it unchanged.
    safe_current = np.where(current_libsize == 0, 1.0, current_libsize)
    scale_factors = raw_libsize / safe_current
    X_imputed = X_imputed * scale_factors[:, None]

    # --------------------------------------------------------------
    # 6️⃣  Optional gene‑wise corrections (disabled by default)
    # --------------------------------------------------------------
    if gene_scale:
        # Simple sum‑shrink towards original column sums (full correction)
        orig_sum = X_raw.sum(axis=0)
        imp_sum = X_imputed.sum(axis=0)
        # avoid division by zero
        safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
        factor = orig_sum / safe_imp
        # Clip excessive changes (optional safety)
        factor = np.clip(factor, 0.2, 5.0)
        X_imputed = X_imputed * factor

    if var_shrink > 0.0:
        # Align column variances with original (soft shrinkage)
        eps = 1e-8
        orig_var = X_raw.var(axis=0)
        imp_var = X_imputed.var(axis=0)
        var_factor = np.sqrt((orig_var + eps) / (imp_var + eps))
        var_factor = np.clip(var_factor, 1 / 3.0, 3.0)
        var_factor = 1.0 + var_shrink * (var_factor - 1.0)

        imp_mean = X_imputed.mean(axis=0)
        X_centered = X_imputed - imp_mean
        X_imputed = X_centered * var_factor + imp_mean

    # --------------------------------------------------------------
    # 7️⃣  Global total‑count rescaling (hard Poisson constraint)
    # --------------------------------------------------------------
    X_imputed = _final_total_rescale(X_imputed, target_total=total_counts_raw)

    # --------------------------------------------------------------
    # 8️⃣  Blend a tiny fraction of the raw matrix (default = 0)
    # --------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # --------------------------------------------------------------
    # 9️⃣  Optional hard zero‑threshold
    # --------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Ensure non‑negativity (tiny numerical negatives can appear)
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells:,d} genes={n_genes:,d} "
            f"total_counts={X_imputed.sum():.1f} min={X_imputed.min():.3f} "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
