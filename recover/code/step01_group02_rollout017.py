import numpy as np
import scprep
import graphtools
import scipy.sparse
import warnings

# ----------------------------------------------------------------------
# Helper functions (must be top‑level – no closures)
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Variance‑stabilising transform (Anscombe/Freeman‑Tukey):
        y = sqrt(x + offset)

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts (non‑negative).
    offset : float
        Small constant added before the square‑root.  0.2 works well for
        typical UMI data.

    Returns
    -------
    np.ndarray
        Transformed matrix, same shape as ``counts``.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the VST:  x = y**2 – offset  (values < 0 are clipped).

    Parameters
    ----------
    transformed : np.ndarray
        Output of ``_vst_transform``.
    offset : float
        Same offset that was used for the forward transform.

    Returns
    -------
    np.ndarray
        Approximation of the original count matrix.
    """
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Scale each gene (column) of the imputed matrix so that its total
    expression moves part‑way toward the total observed expression.
    The scaling factor is limited to ``max_factor`` and interpolated
    with ``shrink`` (0 → no scaling, 1 → full correction).

    Parameters
    ----------
    original : np.ndarray, shape (n_cells, n_genes)
        Raw counts.
    imputed : np.ndarray, shape (n_cells, n_genes)
        Imputed (denoised) counts.
    shrink : float in [0, 1]
        How strong the correction should be.
    max_factor : float
        Upper bound for the correction factor (prevents runaway
        amplification of noisy genes).

    Returns
    -------
    np.ndarray
        Gene‑wise scaled version of ``imputed``.
    """
    # column (gene) sums
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero – if a gene is completely zero after
    # diffusion we simply skip scaling it
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)

    # interpolate between 1 (no change) and the raw factor
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 50,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "auto",  # "auto", "exact", "approximate"
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 1,
    offset: float = 0.2,
    blend: float = 0.0,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.5,
    max_gene_scale_factor: float = 10.0,
    metric: str = "cosine",
    verbose: bool = False,
):
    """
    Denoise a raw UMI count matrix using an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to ``graphtools.Graph``.
    solver : {{'auto', 'exact', 'approximate'}}
        ``'exact'`` uses the dense diffusion operator (more accurate but
        memory‑intensive). ``'approximate'`` uses the Nyström
        approximation (fast). ``'auto'`` picks ``'exact'`` when the
        cell count is ≤ 15 000, otherwise ``'approximate'``.
    offset : float
        Offset for the variance‑stabilising sqrt transform.
    blend : float ∈ [0, 1]
        Fraction of the raw counts mixed back into the final matrix.
        ``0`` means pure diffusion output.
    min_nonzero : float
        Values smaller than this are forced to zero after library‑size
        back‑scaling.
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gene‑wise scaling as described in the helper function.
    metric : str
        Distance metric for neighbour search (``'cosine'`` works well
        for expression data).
    verbose : bool
        If true, prints a short summary of the result.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (continuous, non‑negative).  The matrix
        is still in “count space” – i.e. it can be fed directly to the
        provided evaluation functions.
    """
    # --------------------------------------------------------------
    # 1.  Argument sanitisation & defaults
    # --------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Choose solver automatically if requested
    if solver == "auto":
        solver = "exact" if n_cells <= 15000 else "approximate"

    # --------------------------------------------------------------
    # 2.  Preserve a copy of the raw counts (used for blending)
    # --------------------------------------------------------------
    X_original = X_raw.copy()

    # --------------------------------------------------------------
    # 3.  Variance‑stabilising transform + library‑size normalisation
    # --------------------------------------------------------------
    #   √(x + offset)  →  rows are then normalised to sum = 1.
    X_vst = _vst_transform(X_raw, offset)

    #   library‑size normalise (rows → sum = 1).  ``libsize`` records the
    #   original row‑sums of the VST‑data, which will be used later to
    #   bring the imputed matrix back to count‑scale.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )
    # X_norm shape (n_cells, n_genes); libsize shape (n_cells,)

    # --------------------------------------------------------------
    # 4.  Build the affinity graph (MAGIC)
    # --------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose representation according to the solver mode
    if solver == "exact":
        # Dense representation – more accurate diffusion
        data = scprep.utils.toarray(graph.data)
    else:
        # Nyström low‑rank approximation (fast)
        data = graph.data_nu

    # --------------------------------------------------------------
    # 5.  Diffusion (t steps of the Markov operator)
    # --------------------------------------------------------------
    diff_op = graph.diff_op  # sparse (cells × cells)
    imputed = scprep.utils.toarray(data)  # dense (cells × features)

    if t < 0:
        raise ValueError("Diffusion time ``t`` must be >= 0")
    for _ in range(t):
        # multiplication of sparse × dense is efficient
        imputed = diff_op.dot(imputed)

    # If we used the Nyström approximation we must map back to the
    # original feature space
    if solver != "exact":
        imputed = graph.inverse_transform(imputed, columns=None)

    # --------------------------------------------------------------
    # 6.  Inverse VST and restore original library sizes
    # --------------------------------------------------------------
    X_imputed = _vst_inverse(imputed, offset)          # back to count‑scale
    X_imputed = X_imputed * libsize[:, None]          # re‑apply per‑cell size

    # --------------------------------------------------------------
    # 7.  Optional gene‑wise shrinkage scaling
    # --------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # --------------------------------------------------------------
    # 8.  Optional blending with raw counts
    # --------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # --------------------------------------------------------------
    # 9.  Hard threshold – push sub‑single‑molecule values to zero
    # --------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Remove possible tiny negatives caused by numerical noise
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total = X_imputed.sum()
        nonzero = np.count_nonzero(X_imputed)
        print(
            f"[magic_denoise] cells={n_cells:,} genes={n_genes:,} | "
            f"total_counts={total:.1f} | non‑zero={nonzero:,} | "
            f"min={X_imputed.min():.3f} max={X_imputed.max():.2f}"
        )

    return X_imputed
