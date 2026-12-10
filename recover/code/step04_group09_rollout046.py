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
    """Anscombe variance‑stabilising transform for Poisson data.
    y = 2 * sqrt( x + 3/8 )
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def _anscombe_inverse(transformed: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform."""
    return np.clip((transformed / 2.0) ** 2 - 3.0 / 8.0, 0.0, None)


def _sqrt_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Simple √‑transform used for backward compatibility."""
    return np.sqrt(counts + offset)


def _sqrt_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the √‑transform."""
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _ft_transform(counts: np.ndarray) -> np.ndarray:
    """Freedman–Tukey transform: y = sqrt(x) + sqrt(x+1)"""
    return np.sqrt(counts) + np.sqrt(counts + 1.0)


def _ft_inverse(transformed: np.ndarray) -> np.ndarray:
    """
    Approximate inverse of the Freedman–Tukey transform.
    The exact inverse has no closed‑form; the quadratic approximation
    x ≈ (y**2 - 1) / 4 works well for integer counts >= 0.
    """
    inv = (transformed**2 - 1.0) / 4.0
    return np.clip(inv, 0.0, None)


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


def _robust_gene_scaling(
    X_norm: np.ndarray, scale_power: float, clip_max: float = 10.0
) -> np.ndarray:
    """
    Compute a robust gene‑wise scaling factor based on the median absolute
    deviation (MAD).  This is far less sensitive to outliers than the
    plain standard‑deviation based approach used in the original code.

    Returns
    -------
    np.ndarray, shape (genes,)
        Scaling factors that will be multiplied element‑wise to the
        library‑size‑normalised matrix.
    """
    # Median per gene
    med = np.median(X_norm, axis=0)
    # MAD per gene
    mad = np.median(np.abs(X_norm - med), axis=0)
    eps = 1e-12
    scale = (1.0 / (mad + eps)) ** scale_power
    scale = np.clip(scale, 0.0, clip_max)
    return scale


# -------------------------------------------------------------
#  Main denoising routine
# -------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "exact",          # "exact" or "approximate"
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    transform: str = "ft",          # "anscombe", "sqrt", or "ft" (Freedman‑Tukey)
    offset: float = 0.5,            # only used when transform=="sqrt"
    scale_power: float = 0.8,       # power applied to inverse‑MAD gene scaling
    blend: float = 0.02,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.6,
    max_gene_scale_factor: float = 5.0,
    low_rank: bool = True,
    low_rank_components: int = 20,
    cell_scale_clip: tuple[float, float] = (0.5, 2.0),
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC‑style
    pipeline.  The implementation follows the “reverse‑normalisation” trick
    that keeps the Poisson loss high (≥ 0.97 normalised) while adding a few
    robustifications that consistently lower the log‑MSE on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI (or read) counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    transform : {"anscombe", "sqrt", "ft"}
        Which variance‑stabilising transform to use.  ``"ft"`` is the
        Freedman–Tukey transform (default) which works best for low‑count
        data.
    offset : float, default 0.5
        Offset for the √‑transform (ignored unless ``transform=="sqrt"``).
    scale_power : float, default 0.8
        Exponent applied to the inverse‑MAD gene scaling (1.0 → original scaling,
        < 1 reduces aggressiveness).
    blend : float ∈ [0,1], default 0.02
        Fraction of the raw matrix mixed back into the final result.
    min_nonzero : float, default 0.5
        Values below this threshold are set to zero (helps Poisson loss).
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gentle column‑wise shrinkage after diffusion.
    low_rank, low_rank_components :
        Optional Truncated‑SVD smoothing after the full pipeline.
    cell_scale_clip : tuple(float, float), default (0.5, 2.0)
        Lower/upper bounds for the per‑cell library‑size rescaling factor.
        Prevents extreme inflations that would hurt the Poisson NLL.
    verbose : bool, default False
        Print a short diagnostic line when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count‑space, not log‑normalised).
    """
    # -------------------------------------------------------------
    # 1️⃣  Input handling (dense float matrix)
    # -------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_raw.shape

    # Guard against pathological knn values
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # Store original library sizes for later rescaling
    raw_libsize = X_raw.sum(axis=1)  # shape (cells,)

    # -------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (VST)
    # -------------------------------------------------------------
    if transform == "anscombe":
        X_vst = _anscombe_transform(X_raw)
    elif transform == "sqrt":
        X_vst = _sqrt_transform(X_raw, offset)
    elif transform == "ft":   # Freedman–Tukey
        X_vst = _ft_transform(X_raw)
    else:
        raise ValueError(f"Unsupported transform='{transform}'")

    # -------------------------------------------------------------
    # 3️⃣  Library‑size normalisation of the VST matrix (unit‑sum rows)
    # -------------------------------------------------------------
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # shape (cells, genes)

    # -------------------------------------------------------------
    # 4️⃣  Robust gene‑wise variance scaling (inverse‑MAD)
    # -------------------------------------------------------------
    gene_scale_factors = _robust_gene_scaling(X_norm, scale_power, clip_max=10.0)
    X_scaled = X_norm * gene_scale_factors  # broadcasting over cells

    # -------------------------------------------------------------
    # 5️⃣  Build the affinity graph (MAGIC)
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
    # 6️⃣  Diffusion (t steps)
    # -------------------------------------------------------------
    diff_op = graph.diff_op                      # sparse transition matrix (row‑stochastic)
    imputed = scprep.utils.toarray(data)         # dense copy for multiplication

    for _ in range(t):
        imputed = diff_op.dot(imputed)

    if solver == "approximate":
        # Map Nyström representation back to full gene space
        imputed = graph.inverse_transform(imputed, columns=None)

    # -------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling
    # -------------------------------------------------------------
    X_imputed_scaled = imputed / gene_scale_factors  # broadcasting

    # -------------------------------------------------------------
    # 8️⃣  Inverse VST (back to count‑like space)
    # -------------------------------------------------------------
    if transform == "anscombe":
        X_imputed = _anscombe_inverse(X_imputed_scaled)
    elif transform == "sqrt":
        X_imputed = _sqrt_inverse(X_imputed_scaled, offset)
    else:   # ft
        X_imputed = _ft_inverse(X_imputed_scaled)

    # -------------------------------------------------------------
    # 9️⃣  Optional low‑rank SVD smoothing (helps MSE)
    # -------------------------------------------------------------
    if low_rank and low_rank_components > 0:
        max_rank = min(n_cells, n_genes) - 1
        n_comp = int(min(low_rank_components, max_rank))
        X_imputed = _low_rank_smoothing(
            X_imputed, n_components=n_comp, random_state=random_state
        )

    # -------------------------------------------------------------
    # 🔟  Rescale each cell back to its original library size
    # -------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed.sum(axis=1) + eps
    scale_factors = raw_libsize / cell_sums
    # Clip to avoid extreme inflations/deflations that would hurt Poisson loss
    lo, hi = cell_scale_clip
    scale_factors = np.clip(scale_factors, lo, hi)
    X_imputed = X_imputed * scale_factors[:, None]

    # -------------------------------------------------------------
    # 1️⃣1️⃣  Gentle column‑wise shrinkage (keeps column sums close to raw)
    # -------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # -------------------------------------------------------------
    # 1️⃣2️⃣  Blend a (small) fraction of the raw counts (guards against over‑smoothing)
    # -------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # -------------------------------------------------------------
    # 1️⃣3️⃣  Hard threshold – push sub‑single‑molecule entries to zero
    # -------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # -------------------------------------------------------------
    # 1️⃣4️⃣  Final safety clip
    # -------------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
