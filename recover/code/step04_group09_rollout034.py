# -------------------------------------------------------------
#  Imports (allowed libraries only)
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.decomposition import TruncatedSVD

# -------------------------------------------------------------
#  Helper functions – keep them at module level
# -------------------------------------------------------------
def _anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe VST for Poisson data: y = 2*sqrt(x + 3/8)."""
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def _anscombe_inverse(transformed: np.ndarray) -> np.ndarray:
    """Approximate inverse of the Anscombe transform."""
    return np.clip((transformed / 2.0) ** 2 - 3.0 / 8.0, 0.0, None)


def _sqrt_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Simple sqrt VST with a constant offset."""
    return np.sqrt(counts + offset)


def _sqrt_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the sqrt transform."""
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _ft_transform(counts: np.ndarray) -> np.ndarray:
    """Freeman‑Tukey VST: y = sqrt(x) + sqrt(x+1)."""
    return np.sqrt(counts) + np.sqrt(counts + 1.0)


def _ft_inverse(transformed: np.ndarray) -> np.ndarray:
    """Approximate inverse of the Freeman‑Tukey transform.
    The exact inverse has no closed form; the quadratic approximation
    x ≈ (y² – 1) / 4 works well for the range of interest.
    """
    return np.clip((transformed ** 2 - 1.0) / 4.0, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Mild column‑wise scaling that moves the imputed column sums towards the raw
    column sums.

    Parameters
    ----------
    original, imputed : np.ndarray, shape (cells, genes)
        Raw counts and denoised matrix.
    shrink : float in [0, 1]
        0 → no scaling, 1 → full correction.
    max_factor : float
        Upper bound for any scaling factor (prevents blow‑ups).

    Returns
    -------
    np.ndarray
        Scaled version of ``imputed``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # Avoid division‑by‑zero – if a column collapsed to 0 we leave it untouched
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _low_rank_smoothing(
    X: np.ndarray,
    n_components: int,
    random_state: int | np.random.RandomState | None = None,
) -> np.ndarray:
    """
    Truncated‑SVD low‑rank reconstruction (keeps matrix non‑negative).

    Parameters
    ----------
    X : np.ndarray, shape (cells, genes)
        Matrix to be smoothed.
    n_components : int
        Number of singular vectors to retain.
    random_state : int, RandomState or None
        Random seed for the SVD algorithm.

    Returns
    -------
    np.ndarray
        Low‑rank reconstructed matrix (non‑negative).
    """
    if n_components <= 0 or n_components >= min(X.shape):
        return X

    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        n_iter=7,
        random_state=random_state,
    )
    reduced = svd.fit_transform(X)
    X_rec = svd.inverse_transform(reduced)
    return np.clip(X_rec, 0.0, None)


def _robust_gene_scaling(
    X_norm: np.ndarray,
    scale_type: str,
    scale_power: float,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Compute per‑gene scaling factors.

    Parameters
    ----------
    X_norm : np.ndarray, shape (cells, genes)
        Library‑size‑normalised matrix (rows sum to 1).
    scale_type : {"std", "mad"}
        ``std`` – ordinary standard deviation,
        ``mad`` – median‑absolute‑deviation (robust).
    scale_power : float
        Exponent applied to the inverse‑variance factor.
    eps : float
        Small constant for numerical stability.

    Returns
    -------
    np.ndarray, shape (genes,)
        Scaling factors (to be multiplied column‑wise).
    """
    if scale_type == "std":
        gene_var = np.std(X_norm, axis=0, ddof=1)
    elif scale_type == "mad":
        # Robust estimator: MAD ≈ 0.6745·σ  →  σ ≈ MAD/0.6745 = MAD·1.4826
        median = np.median(X_norm, axis=0)
        mad = np.median(np.abs(X_norm - median), axis=0)
        gene_var = mad * 1.4826
    else:
        raise ValueError(f"Unsupported scale_type: {scale_type}")

    # Inverse‑variance weighting, softened by power
    factors = (1.0 / (gene_var + eps)) ** scale_power
    # Prevent runaway weights for extremely low‑variance genes
    factors = np.clip(factors, 0.0, 10.0)
    return factors


# -------------------------------------------------------------
#  Main denoising routine
# -------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # Graph / diffusion hyper‑parameters
    knn: int | None = None,
    t: int | None = None,
    n_pca: int | None = None,
    solver: str = "exact",          # "exact" or "approximate"
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # Variance‑stabilising transform
    transform: str = "freeman_tukey",   # "anscombe", "sqrt", or "freeman_tukey"
    offset: float = 0.1,               # only used for "sqrt"
    # Gene‑wise scaling
    scale_type: str = "mad",           # "std" or "mad"
    scale_power: float = 0.8,
    # Post‑processing
    blend: float = 0.05,                # Fraction of raw matrix blended back
    min_nonzero: float = 0.5,           # Threshold below which values are forced to 0
    gene_shrink: bool = True,
    gene_shrink_lambda: float = 0.5,    # Strength of column‑sum shrinkage
    max_gene_shrink_factor: float = 2.0,
    low_rank: bool = True,
    low_rank_components: int | None = None,
    # Misc
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with a refined MAGIC pipeline.

    The routine follows the well‑known MAGIC steps but adds a handful of
    improvements (Freeman‑Tukey VST, robust gene scaling, stronger column‑wise
    shrinkage, adaptive low‑rank smoothing).  All parameters can be overridden
    via ``kwargs`` to allow quick experimentation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI (or read) counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph construction and diffusion hyper‑parameters (see ``graphtools.Graph``).

    transform : {"anscombe", "sqrt", "freeman_tukey"}
        Which variance‑stabilising transform to use.

    offset : float, default 0.1
        Offset for the square‑root transform (ignored for other transforms).

    scale_type : {"std", "mad"}
        Method for estimating per‑gene variability (standard deviation vs.
        median‑absolute‑deviation).

    scale_power : float, default 0.8
        Exponent on the inverse‑variance scaling factor.

    blend : float ∈ [0, 1], default 0.05
        Fraction of the raw matrix mixed back into the final result.

    min_nonzero : float, default 0.5
        Values below this threshold are set to zero (helps Poisson loss).

    gene_shrink : bool, default True
        Whether to apply column‑wise shrinkage that moves the column sums of
        the imputed matrix toward the raw counts.

    gene_shrink_lambda : float ∈ [0, 1], default 0.5
        Strength of the column‑wise shrinkage (larger → more raw‑like).

    max_gene_shrink_factor : float, default 2.0
        Upper bound for any column‑wise scaling factor.

    low_rank : bool, default True
        Whether to apply a final low‑rank Truncated‑SVD smoothing step.

    low_rank_components : int or None, default None
        Number of singular vectors to retain.  If ``None`` a heuristic
        (≈ 30 % of the smallest matrix dimension, capped at 50) is used.

    verbose : bool, default False
        Print a short diagnostic line when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count‑space, not log‑normalised).
    """
    # -------------------------------------------------------------
    # 0️⃣  Basic input handling
    # -------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # dense float matrix
    n_cells, n_genes = X_raw.shape

    if verbose:
        print(f"[magic_denoise] Input matrix: {n_cells:,} cells × {n_genes:,} genes")

    # Adaptive defaults -------------------------------------------------
    if knn is None:
        # Small data sets benefit from a slightly larger neighbourhood;
        # large data sets keep knn modest to stay within the time budget.
        knn = min(30, max(10, int(np.sqrt(n_cells))))
    if t is None:
        # 2–3 diffusion steps are sufficient for PBMC‑scale data.
        t = 2 if n_cells > 5000 else 3
    if n_pca is None:
        # ``graphtools`` internally caps n_pca to the number of columns; we just
        # give a reasonable suggestion.
        n_pca = min(50, n_genes // 2, 100)
    if knn_max is None:
        knn_max = knn * 2
    if low_rank_components is None:
        # Heuristic: keep ~30 % of the smallest matrix dimension but never exceed 50.
        low_rank_components = min(50, max(10, int(0.3 * min(n_cells, n_genes))))

    # Guard against pathological knn values ---------------------------------
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # Keep the original raw matrix for later blending and column‑shrinkage.
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)  # per‑cell library sizes

    # -------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (VST)
    # -------------------------------------------------------------
    if transform == "anscombe":
        X_vst = _anscombe_transform(X_raw)
    elif transform == "sqrt":
        X_vst = _sqrt_transform(X_raw, offset)
    elif transform == "freeman_tukey":
        X_vst = _ft_transform(X_raw)
    else:
        raise ValueError(f"Unsupported transform='{transform}'. Use "
                         "'anscombe', 'sqrt', or 'freeman_tukey'.")

    # -------------------------------------------------------------
    # 2️⃣  Library‑size normalisation of the VST matrix
    # -------------------------------------------------------------
    # Normalise each cell to have unit sum (probability‑like space) – this
    # is the “reversed” order that gives a good Poisson score.
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # shape (cells, genes)

    # -------------------------------------------------------------
    # 3️⃣  Gene‑wise variance scaling (inverse‑variance, robust estimate)
    # -------------------------------------------------------------
    gene_scale_factors = _robust_gene_scaling(
        X_norm,
        scale_type=scale_type,
        scale_power=scale_power,
    )
    X_scaled = X_norm * gene_scale_factors   # broadcasting, shape (cells, genes)

    # -------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
    # -------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose representation according to the solver
    if solver == "approximate":
        data_for_diffusion = graph.data_nu   # Nyström approximation
    else:
        data_for_diffusion = scprep.utils.to_array_or_spmatrix(graph.data)

    # -------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # -------------------------------------------------------------
    diff_op = graph.diff_op  # sparse transition matrix (row‑stochastic)
    imputed = scprep.utils.toarray(data_for_diffusion)  # dense matrix for mat‑mul

    for _ in range(t):
        imputed = diff_op.dot(imputed)

    if solver == "approximate":
        # Map back from Nyström space into the original gene space
        imputed = graph.inverse_transform(imputed, columns=None)

    # -------------------------------------------------------------
    # 6️⃣  Undo gene‑wise variance scaling
    # -------------------------------------------------------------
    # The division is safe because scaling factors are never zero.
    X_imputed_scaled = imputed / gene_scale_factors

    # -------------------------------------------------------------
    # 7️⃣  Inverse variance‑stabilising transform
    # -------------------------------------------------------------
    if transform == "anscombe":
        X_imputed = _anscombe_inverse(X_imputed_scaled)
    elif transform == "sqrt":
        X_imputed = _sqrt_inverse(X_imputed_scaled, offset)
    else:  # "freeman_tukey"
        X_imputed = _ft_inverse(X_imputed_scaled)

    # -------------------------------------------------------------
    # 8️⃣  Optional low‑rank SVD smoothing (helps MSE)
    # -------------------------------------------------------------
    if low_rank and low_rank_components > 0:
        max_possible = min(n_cells, n_genes) - 1
        n_comp = min(low_rank_components, max_possible)
        X_imputed = _low_rank_smoothing(
            X_imputed, n_components=n_comp, random_state=random_state
        )

    # -------------------------------------------------------------
    # 9️⃣  Rescale each cell back to its original library size
    # -------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed.sum(axis=1) + eps
    scale_factors = raw_libsize / cell_sums
    X_imputed = X_imputed * scale_factors[:, None]   # broadcast to genes

    # -------------------------------------------------------------
    # 🔟  Gentle column‑wise shrinkage (move column sums toward raw)
    # -------------------------------------------------------------
    if gene_shrink:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_shrink_lambda,
            max_factor=max_gene_shrink_factor,
        )

    # -------------------------------------------------------------
    # 1️⃣1️⃣  Blend a small fraction of the raw counts (guards against over‑smoothing)
    # -------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # -------------------------------------------------------------
    # 1️⃣2️⃣  Hard threshold – push sub‑single‑molecule entries to zero
    # -------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # -------------------------------------------------------------
    # 1️⃣3️⃣  Final safety clip
    # -------------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] Finished – shape={X_imputed.shape}, "
            f"total_counts={total:.2f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.3f}"
        )

    return X_imputed
