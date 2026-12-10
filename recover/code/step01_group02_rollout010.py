# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# ----------------------------------------------------------------------
#  Author:  Your name (or keep the original author’s name)
#  License: BSD‑3‑Clause (compatible with the original implementation)
# ----------------------------------------------------------------------

import numpy as np
import scprep
import graphtools


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Variance‑stabilising √(x + offset) transform."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the VST:  x = y² – offset (clipped at 0)."""
    return np.clip(np.square(transformed) - offset, 0, None)


def _log_transform(counts: np.ndarray) -> np.ndarray:
    """Log1p transform (used when transform='log')."""
    return np.log1p(counts)


def _log_inverse(transformed: np.ndarray) -> np.ndarray:
    """Inverse of log1p."""
    return np.expm1(transformed)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that nudges column sums of ``imputed`` toward the
    column sums of ``original``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero – treat an all‑zero column as already “scaled”
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # interpolate between 1 (no change) and the raw factor
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _gene_adaptive_blend(
    imputed: np.ndarray,
    raw: np.ndarray,
    blend: float,
) -> np.ndarray:
    """
    Blend raw counts back into the imputed matrix *per gene*.
    Low‑expressed genes receive a larger portion of the raw signal,
    high‑expressed genes are left almost untouched.
    """
    if blend <= 0.0:
        return imputed

    # gene‑wise mean expression (raw space)
    gene_means = raw.mean(axis=0)                # (genes,)
    max_mean = gene_means.max()
    # Normalise to [0, 1] – high means → small weight, low means → large weight
    weight = 1.0 - gene_means / (max_mean + 1e-12)
    weight = np.clip(weight, 0, 1) * blend        # final per‑gene blend proportion
    # broadcast to (cells, genes)
    weight = weight[np.newaxis, :]

    return (1.0 - weight) * imputed + weight * raw


def magic_denoise(X, **kwargs):
    """
    Denoise raw scRNA‑seq count matrix (cells × genes) using an
    improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer counts.
    knn : int, optional (default 20)
        Number of nearest neighbours for the affinity graph.
    t : int, optional (default 2)
        Diffusion time (integer power of the diffusion operator).
    n_pca : int, optional (default 50)
        Number of PCA dimensions used for graph construction.
    solver : {"approximate", "exact"}, optional (default "approximate")
        ``approximate`` = Nyström (fast), ``exact`` = dense diffusion.
    decay : float, optional (default 0.5)
        Kernel decay parameter for the affinity graph.
    knn_max : int, optional (default ``knn * 2``)
        Upper bound on the number of neighbours examined while building the graph.
    random_state : int or ``np.random.RandomState``, optional
        Random seed for reproducible graph construction.
    n_jobs : int, optional (default 2)
        Number of CPU cores used by graphtools.
    offset : float, optional (default 0.5)
        Offset for the variance‑stabilising transform (ignored when
        ``transform="log"``).
    transform : {"vst", "log"}, optional (default "vst")
        Which forward transform to use before normalisation.
    blend : float in [0, 1], optional (default 0.05)
        Global maximum mixing proportion of the raw counts.  The actual
        proportion is adapted per gene (see ``_gene_adaptive_blend``).
    min_nonzero : float, optional (default 0.5)
        Values smaller than this threshold are set to zero after the
        library‑size back‑scaling step.
    gene_scale : bool, optional (default True)
        Whether to apply the mild gene‑wise shrinkage scaling.
    gene_scale_lambda : float, optional (default 0.1)
        Shrinkage strength (0 = no scaling, 1 = full correction).
    max_gene_scale_factor : float, optional (default 3.0)
        Upper bound for the gene‑wise scaling factor (prevents blow‑up).
    verbose : bool, optional (default False)
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1.  Parameter handling
    # ------------------------------------------------------------------
    knn = kwargs.get("knn", 20)
    t = kwargs.get("t", 2)
    n_pca = kwargs.get("n_pca", 50)
    solver = kwargs.get("solver", "approximate")
    decay = kwargs.get("decay", 0.5)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 2)
    offset = kwargs.get("offset", 0.5)
    transform = kwargs.get("transform", "vst")          # "vst" or "log"
    blend = kwargs.get("blend", 0.05)
    min_nonzero = kwargs.get("min_nonzero", 0.5)
    gene_scale = kwargs.get("gene_scale", True)
    gene_scale_lambda = kwargs.get("gene_scale_lambda", 0.1)
    max_gene_scale_factor = kwargs.get("max_gene_scale_factor", 3.0)
    verbose = kwargs.get("verbose", False)

    # ------------------------------------------------------------------
    # 2.  Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the raw counts – used for blending & scaling
    X_original = X_raw.copy()

    # ------------------------------------------------------------------
    # 3.  Forward transform + library‑size normalisation
    # ------------------------------------------------------------------
    if transform == "log":
        X_tf = _log_transform(X_raw)
    else:   # vst (default)
        X_tf = _vst_transform(X_raw, offset)

    # Normalise each cell to sum = 1 (the library size is stored for later)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_tf,
        rescale=1.0,
        return_library_size=True,
    )   # shape (cells, genes)

    # ------------------------------------------------------------------
    # 4.  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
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

    # Choose representation according to solver
    if solver == "approximate":
        # Nyström low‑rank approximation (fast)
        data = graph.data_nu
    else:
        # exact dense representation
        data = scprep.utils.toarray(graph.data)

    # ------------------------------------------------------------------
    # 5.  Diffusion (t steps of the Markov operator)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                       # sparse (cells × cells)
    data_imputed = scprep.utils.toarray(data)     # dense (cells × features)

    if t > 1:
        for _ in range(t):
            data_imputed = diff_op.dot(data_imputed)
    elif t == 1:
        data_imputed = diff_op.dot(data_imputed)
    # t == 0 → keep the graph‑projected data (no diffusion)

    # If we used the Nyström approximation we must go back to the original
    # gene space before the inverse transform.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 6.  Inverse transform & restore original library sizes
    # ------------------------------------------------------------------
    if transform == "log":
        X_imputed = _log_inverse(data_imputed)
    else:
        X_imputed = _vst_inverse(data_imputed, offset)

    # Undo the per‑cell library‑size normalisation
    X_imputed = X_imputed * libsize[:, None]

    # ------------------------------------------------------------------
    # 7.  Gene‑wise shrinkage (optional, very mild)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 8.  Adaptive blending of raw counts (prevents over‑smoothing)
    # ------------------------------------------------------------------
    X_imputed = _gene_adaptive_blend(
        imputed=X_imputed,
        raw=X_original,
        blend=blend,
    )

    # ------------------------------------------------------------------
    # 9.  Hard threshold – sub‑single‑molecule values → 0
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Clip any tiny numerical negatives that might have appeared
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,} genes={n_genes:,} | "
            f"total_counts={total:.2f} | min={X_imputed.min():.3f} "
            f"| max={X_imputed.max():.3f}"
        )

    return X_imputed
