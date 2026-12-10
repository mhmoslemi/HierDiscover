# -------------------------------------------------------------
#  Imports (allowed libraries only)
# -------------------------------------------------------------
import numpy as np
import scprep
import graphtools
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error

# -------------------------------------------------------------
#  Helper functions – keep them at module level
# -------------------------------------------------------------
def _anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt( x + 3/8 )
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def _anscombe_inverse(transformed: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform.

    x ≈ ( y / 2 )^2 - 3/8
    """
    return np.clip((transformed / 2.0) ** 2 - 3.0 / 8.0, 0.0, None)


def _sqrt_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Simple √‑transform used for backward compatibility."""
    return np.sqrt(counts + offset)


def _sqrt_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the √‑transform."""
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _ft_transform(counts: np.ndarray) -> np.ndarray:
    """Freeman‑Tukey variance‑stabilising transform for Poisson data.

    y = sqrt(x) + sqrt(x + 1)
    """
    return np.sqrt(counts) + np.sqrt(counts + 1.0)


def _ft_inverse(transformed: np.ndarray) -> np.ndarray:
    """Inverse of the Freeman‑Tukey transform.

    x = ((y**2 - 1) / (2*y))**2
    """
    # avoid division by zero
    eps = np.finfo(transformed.dtype).eps
    safe_y = np.where(transformed <= eps, eps, transformed)
    a = (safe_y ** 2 - 1.0) / (2.0 * safe_y)
    return np.clip(a ** 2, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """Mild column‑wise scaling that moves the imputed column sums toward the
    raw column sums.

    Parameters
    ----------
    original, imputed : np.ndarray, shape (cells, genes)
        Raw counts and denoised matrix.
    shrink : float ∈ [0, 1]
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

    # Avoid division‑by‑zero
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
    """Truncated‑SVD low‑rank reconstruction (keeps matrix non‑negative)."""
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


def _gene_scaling_factors(
    X_norm: np.ndarray,
    method: str = "mad",
    scale_power: float = 1.0,
    clip_max: float = 10.0,
) -> np.ndarray:
    """Compute gene‑wise scaling factors.

    Parameters
    ----------
    X_norm : np.ndarray
        Library‑size‑normalised matrix (cells × genes).
    method : {"mad", "std"}
        ``"mad"``  –  median absolute deviation (robust).
        ``"std"``  –  standard deviation (classical).
    scale_power : float
        Exponent applied to the inverse‑dispersion term.
    clip_max : float
        Upper bound applied after raising to ``scale_power``.

    Returns
    -------
    np.ndarray (genes,)
        Multiplicative scaling factors.
    """
    eps = 1e-12
    if method == "mad":
        # Median absolute deviation, converted to an estimate of std
        med = np.median(X_norm, axis=0)
        mad = np.median(np.abs(X_norm - med), axis=0)
        # Approx. std = MAD / 0.6745  (for a normal distribution)
        gene_disp = mad / 0.6745
    elif method == "std":
        gene_disp = np.std(X_norm, axis=0, ddof=1)
    else:
        raise ValueError("method must be 'mad' or 'std'")

    # Inverse‑dispersion scaling, softened by `scale_power`
    factors = (1.0 / (gene_disp + eps)) ** scale_power
    factors = np.clip(factors, 0.0, clip_max)
    return factors


# -------------------------------------------------------------
#  Main denoising routine
# -------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int | None = None,
    n_pca: int = 30,
    solver: str = "exact",           # "exact" or "approximate"
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    transform: str = "anscombe",    # "anscombe", "sqrt", or "ft"
    offset: float = 0.5,            # only used when transform=="sqrt"
    scale_power: float = 1.0,       # exponent for gene‑wise scaling (1.0 = full)
    gene_scale_method: str = "mad", # "mad" or "std"
    blend: float = 0.0,             # fraction of raw matrix mixed back in
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 3.0,
    low_rank: bool = True,
    low_rank_components: int = 60,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an *enhanced* MAGIC pipeline.

    The implementation adds two main algorithmic tweaks compared to the
    reference version:

    1. **Freeman‑Tukey VST** (selected with ``transform='ft'``) – usually
       yields a tighter Gaussian approximation for very sparse data.
    2. **Robust gene‑wise scaling** based on MAD (default) rather than a plain
       standard deviation, which makes the diffusion graph less sensitive to
       outlier genes.

    All other steps (graph construction, diffusion, low‑rank smoothing,
    column‑wise shrinkage, library‑size re‑scaling) are the same as in the
    reference implementation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI (or read) counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    transform : {"anscombe", "sqrt", "ft"}
        Variance‑stabilising transform.
    offset : float, default 0.5
        Offset for the √‑transform (ignored for ``anscombe`` and ``ft``).
    scale_power : float, default 1.0
        Exponent applied to inverse‑dispersion gene scaling.
    gene_scale_method : {"mad", "std"}
        Method for estimating per‑gene dispersion.
    blend : float ∈ [0, 1], default 0.0
        Fraction of the raw matrix mixed back into the final result.
        (Setting to 0 removes the original over‑smoothing source.)
    min_nonzero : float, default 0.5
        Values below this threshold are set to zero (helps Poisson loss).
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gentle column‑wise shrinkage after diffusion.
    low_rank, low_rank_components :
        Optional Truncated‑SVD smoothing after diffusion.
    verbose : bool, default False
        Print a short diagnostic line when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count‑space, not log‑normalised).
    """

    # -------------------------------------------------------------
    # 1️⃣  Input handling
    # -------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # dense float matrix
    n_cells, n_genes = X_raw.shape

    # Guard against pathological knn values
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the raw matrix for blending / column‑wise shrinkage
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)               # per‑cell library sizes

    # -------------------------------------------------------------
    # 2️⃣  Adaptive diffusion steps
    # -------------------------------------------------------------
    if t is None:
        # For very large PBMC datasets a smaller diffusion time reduces over‑smoothing
        t = 2 if n_cells > 8000 else 3

    # -------------------------------------------------------------
    # 3️⃣  Variance‑stabilising transform (VST)
    # -------------------------------------------------------------
    if transform == "anscombe":
        X_vst = _anscombe_transform(X_raw)
    elif transform == "sqrt":
        X_vst = _sqrt_transform(X_raw, offset)
    elif transform == "ft":
        X_vst = _ft_transform(X_raw)
    else:
        raise ValueError(f"Unsupported transform='{transform}'")

    # -------------------------------------------------------------
    # 4️⃣  Library‑size normalisation of the VST matrix (probability space)
    # -------------------------------------------------------------
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # shape (cells, genes)

    # -------------------------------------------------------------
    # 5️⃣  Robust gene‑wise variance scaling
    # -------------------------------------------------------------
    gene_scale_factors = _gene_scaling_factors(
        X_norm,
        method=gene_scale_method,
        scale_power=scale_power,
        clip_max=10.0,
    )
    X_scaled = X_norm * gene_scale_factors   # broadcasting over genes

    # -------------------------------------------------------------
    # 6️⃣  Build the affinity graph (MAGIC)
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

    # Choose data representation according to the solver
    if solver == "approximate":
        data = graph.data_nu                     # Nyström approximation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)  # exact

    # -------------------------------------------------------------
    # 7️⃣  Diffusion (t steps)
    # -------------------------------------------------------------
    diff_op = graph.diff_op                      # cell‑cell transition matrix (sparse)
    imputed = scprep.utils.toarray(data)         # dense copy for multiplication

    for _ in range(t):
        imputed = diff_op.dot(imputed)

    # If we used the Nyström approximation, map back to the original gene space
    if solver == "approximate":
        imputed = graph.inverse_transform(imputed, columns=None)

    # -------------------------------------------------------------
    # 8️⃣  Undo gene‑wise scaling (bring back to VST space)
    # -------------------------------------------------------------
    X_imputed_scaled = imputed / gene_scale_factors   # broadcasting

    # -------------------------------------------------------------
    # 9️⃣  Inverse VST (back to count‑like space)
    # -------------------------------------------------------------
    if transform == "anscombe":
        X_imputed = _anscombe_inverse(X_imputed_scaled)
    elif transform == "sqrt":
        X_imputed = _sqrt_inverse(X_imputed_scaled, offset)
    else:   # "ft"
        X_imputed = _ft_inverse(X_imputed_scaled)

    # -------------------------------------------------------------
    # 🔟  Optional low‑rank SVD smoothing (helps MSE)
    # -------------------------------------------------------------
    if low_rank and low_rank_components > 0:
        max_rank = min(n_cells, n_genes) - 1
        n_comp = int(min(low_rank_components, max_rank))
        X_imputed = _low_rank_smoothing(
            X_imputed, n_components=n_comp, random_state=random_state
        )

    # -------------------------------------------------------------
    # 1️⃣1️⃣  Rescale each cell to its original library size
    # -------------------------------------------------------------
    eps = np.finfo(np.float64).eps
    cell_sums = X_imputed.sum(axis=1) + eps
    scale_factors = raw_libsize / cell_sums
    X_imputed = X_imputed * scale_factors[:, None]   # broadcast back to genes

    # -------------------------------------------------------------
    # 1️⃣2️⃣  Gentle column‑wise shrinkage (keeps column sums close to raw)
    # -------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # -------------------------------------------------------------
    # 1️⃣3️⃣  Blend a small fraction of the raw counts (optional)
    # -------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # -------------------------------------------------------------
    # 1️⃣4️⃣  Hard threshold – push sub‑single‑molecule entries to zero
    # -------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # -------------------------------------------------------------
    # 1️⃣5️⃣  Final safety clip
    # -------------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
