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
    """Inverse of the Anscombe transform.

    x ≈ ( y / 2 )² – 3/8
    """
    return np.clip((transformed / 2.0) ** 2 - 3.0 / 8.0, 0.0, None)


def _sqrt_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Simple √‑transform (kept for compatibility)."""
    return np.sqrt(counts + offset)


def _sqrt_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the √‑transform."""
    return np.clip(np.square(transformed) - offset, 0.0, None)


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

    # avoid division‑by‑zero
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
        n_iter=10,           # more power‑iterations → tighter reconstruction
        random_state=random_state,
    )
    reduced = svd.fit_transform(X)
    X_rec = svd.inverse_transform(reduced)
    return np.clip(X_rec, 0.0, None)


def _robust_gene_scaling_factors(
    X_norm: np.ndarray,
    scale_power: float = 0.7,
    eps: float = 1e-12,
    clip_max: float = 10.0,
) -> np.ndarray:
    """
    Gene‑wise scaling using a robust estimate (MAD).  Falls back to the
    standard deviation when the MAD is zero.
    """
    # median per gene
    med = np.median(X_norm, axis=0)
    # median‑absolute‑deviation
    mad = np.median(np.abs(X_norm - med), axis=0)
    # fallback to std for genes with vanishing MAD
    mad = np.where(mad < eps, np.std(X_norm, axis=0, ddof=1), mad)

    factors = (1.0 / (mad + eps)) ** scale_power
    factors = np.clip(factors, 0.0, clip_max)

    # guard against exact zeros (should not happen after clipping)
    factors = np.where(factors == 0, 1.0, factors)
    return factors


def _auto_params(n_cells: int, n_genes: int):
    """
    Return sensible defaults that adapt to the dataset size.
    - knn   : ~sqrt(N) but bounded to [10, 50]
    - n_pca : at most 50 components, at least 5, never more than half the genes
    - low‑rank components : ~10 % of the smaller matrix dimension, capped at 50
    """
    knn = max(10, min(int(np.sqrt(n_cells)), 50))
    knn = min(knn, max(2, n_cells - 1))

    n_pca = min(50, max(5, n_genes // 2))

    low_rank_components = int(min(n_cells, n_genes) * 0.10)
    low_rank_components = max(5, min(low_rank_components, 50))

    return knn, n_pca, low_rank_components


# -------------------------------------------------------------
#  Main denoising routine
# -------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # graph / diffusion parameters (can be overridden by the caller)
    knn: int | None = None,
    t: int = 3,
    n_pca: int | None = None,
    solver: str = "exact",          # "exact" or "approximate"
    decay: float = 0.7,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # variance‑stabilising transform
    transform: str = "anscombe",    # "anscombe" or "sqrt"
    offset: float = 0.5,            # only used when transform=="sqrt"
    # gene‑wise scaling
    scale_power: float = 0.7,       # exponent on the inverse‑MAD/std
    robust_gene_scaling: bool = True,
    # post‑processing
    blend: float = 0.10,            # fraction of raw matrix blended back
    min_nonzero: float = 0.5,       # values below are forced to zero
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.45,
    max_gene_scale_factor: float = 3.0,
    low_rank: bool = True,
    low_rank_components: int | None = None,
    # misc
    verbose: bool = False,
) -> np.ndarray:
    """
    Improved MAGIC‑style denoising for raw scRNA‑seq count matrices.

    The pipeline follows the “reverse‑normalisation” order that proved
    essential for a good Poisson loss, and adds a few refinements:

    • Adaptive defaults for *knn*, *n_pca* and low‑rank rank based on the data
      size (larger neighbourhoods for larger experiments).
    • Robust gene‑wise scaling based on the median‑absolute‑deviation
      (optional, falls back to a classic std‑based scaling).
    • Slightly stronger kernel decay (0.7) and the classic diffusion depth
      *t* = 3.
    • Higher blending with the raw counts and a more aggressive column‑wise
      shrinkage (``gene_scale_lambda``) to keep gene totals close to the
      original library.
    • Low‑rank SVD post‑processing with more iterations for a tighter
      reconstruction.
    • Hard thresholding (< min_nonzero) to preserve the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI (or read) counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph‑construction and diffusion hyper‑parameters.
    transform : {"anscombe", "sqrt"}
        Which variance‑stabilising transform to use.
    offset : float
        Offset used only for the √‑transform.
    scale_power : float
        Exponent applied to the inverse‑MAD/std gene scaling.
    robust_gene_scaling : bool
        Use MAD‑based scaling when ``True`` (default).
    blend : float ∈ [0, 1]
        Fraction of the raw matrix mixed back into the final result.
    min_nonzero : float
        Values below this threshold are set to zero (helps Poisson loss).
    gene_scale, gene_scale_lambda, max_gene_scale_factor
        Gentle column‑wise shrinkage after diffusion.
    low_rank, low_rank_components
        Optional Truncated‑SVD smoothing after diffusion.
    verbose : bool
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

    # -------------------------------------------------------------
    # 2️⃣  Adaptive defaults (if the caller left them as ``None``)
    # -------------------------------------------------------------
    if knn is None or n_pca is None or low_rank_components is None:
        a_knn, a_n_pca, a_lr = _auto_params(n_cells, n_genes)
        knn = knn if knn is not None else a_knn
        n_pca = n_pca if n_pca is not None else a_n_pca
        low_rank_components = (
            low_rank_components if low_rank_components is not None else a_lr
        )

    # Guard against pathological values
    knn = min(knn, max(2, n_cells - 1))
    if knn_max is None:
        knn_max = knn * 2

    # Keep the original matrix for blending & column‑wise shrinkage
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                     # per‑cell library sizes

    # -------------------------------------------------------------
    # 3️⃣  Variance‑stabilising transform (VST)
    # -------------------------------------------------------------
    if transform == "anscombe":
        X_vst = _anscombe_transform(X_raw)
    elif transform == "sqrt":
        X_vst = _sqrt_transform(X_raw, offset)
    else:
        raise ValueError(f"Unsupported transform='{transform}'")

    # -------------------------------------------------------------
    # 4️⃣  Library‑size normalisation of the VST matrix (probability space)
    # -------------------------------------------------------------
    eps = 1e-12
    cell_sum = X_vst.sum(axis=1, keepdims=True)
    cell_sum[cell_sum == 0] = 1.0          # avoid division‑by‑zero
    X_norm = X_vst / cell_sum              # each cell now sums to 1

    # -------------------------------------------------------------
    # 5️⃣  Gene‑wise variance scaling (robust)
    # -------------------------------------------------------------
    if robust_gene_scaling:
        gene_scale_factors = _robust_gene_scaling_factors(
            X_norm,
            scale_power=scale_power,
            eps=eps,
            clip_max=10.0,
        )
    else:
        gene_std = np.std(X_norm, axis=0, ddof=1)
        gene_scale_factors = (1.0 / (gene_std + eps)) ** scale_power
        gene_scale_factors = np.clip(gene_scale_factors, 0.0, 10.0)

    X_scaled = X_norm * gene_scale_factors   # (cells, genes)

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

    # -----------------------------------------------------------------
    # 7️⃣  Choose data representation (exact vs. Nyström approx)
    # -----------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        # ``graph.data`` may be dense or sparse – ``toarray`` handles both
        data = scprep.utils.toarray(graph.data)

    # -----------------------------------------------------------------
    # 8️⃣  Diffusion (t steps)
    # -----------------------------------------------------------------
    diff_op = graph.diff_op                # sparse cell‑cell transition matrix
    imputed = data.copy()                  # dense (cells × genes)

    for _ in range(t):
        imputed = diff_op.dot(imputed)     # each step = one diffusion‑hop

    if solver == "approximate":
        # map the Nyström‑projected result back to full gene space
        imputed = graph.inverse_transform(imputed, columns=None)

    # -------------------------------------------------------------
    # 9️⃣  Undo gene‑wise scaling
    # -------------------------------------------------------------
    X_imputed_scaled = imputed / gene_scale_factors   # broadcasting

    # -------------------------------------------------------------
    # 🔟  Inverse VST (back to count‑like space)
    # -------------------------------------------------------------
    if transform == "anscombe":
        X_imputed = _anscombe_inverse(X_imputed_scaled)
    else:
        X_imputed = _sqrt_inverse(X_imputed_scaled, offset)

    # -------------------------------------------------------------
    # 1️⃣1️⃣  Optional low‑rank SVD smoothing (helps MSE)
    # -------------------------------------------------------------
    if low_rank and low_rank_components > 0:
        max_rank = min(n_cells, n_genes) - 1
        n_comp = int(min(low_rank_components, max_rank))
        X_imputed = _low_rank_smoothing(
            X_imputed,
            n_components=n_comp,
            random_state=random_state,
        )

    # -------------------------------------------------------------
    # 1️⃣2️⃣  Rescale each cell to its original library size
    # -------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1) + eps
    scale_factors = raw_libsize / cell_sums
    X_imputed = X_imputed * scale_factors[:, None]   # broadcast back to genes

    # -------------------------------------------------------------
    # 1️⃣3️⃣  Gentle column‑wise shrinkage (keeps column sums close to raw)
    # -------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # -------------------------------------------------------------
    # 1️⃣4️⃣  Blend a small fraction of the raw counts (guards against over‑smoothing)
    # -------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # -------------------------------------------------------------
    # 1️⃣5️⃣  Hard threshold – push sub‑single‑molecule entries to zero
    # -------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # -------------------------------------------------------------
    # 1️⃣6️⃣  Final safety clip
    # -------------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"knn={knn}, t={t}, n_pca={n_pca}, low_rank={low_rank_components}, "
            f"total_counts={X_imputed.sum():.2f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.3f}"
        )

    return X_imputed
