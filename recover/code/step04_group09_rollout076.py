# -------------------------------------------------------------
#  Imports (allowed libraries only)
# -------------------------------------------------------------
import numpy as np
import scprep
import graphtools
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD

# -------------------------------------------------------------
#  Helper functions – keep them at module level
# -------------------------------------------------------------
def _anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data."""
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def _anscombe_inverse(transformed: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform."""
    return np.clip((transformed / 2.0) ** 2 - 3.0 / 8.0, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Mild column‑wise scaling that moves the imputed column sums toward the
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


# -------------------------------------------------------------
#  Main denoising routine
# -------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # graph / diffusion hyper‑parameters
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "exact",              # "exact" or "approximate"
    decay: float = 0.5,
    knn_max: int | None = None,
    metric: str = "cosine",             # distance metric for the k‑NN graph
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # variance‑stabilising transform
    transform: str = "anscombe",        # "anscombe" (default) or "sqrt"
    offset: float = 0.5,                # unused for anscombe
    # gene‑wise scaling
    scale_power: float = 0.6,
    # post‑processing
    low_rank: bool = True,
    low_rank_components: int = 50,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.1,
    max_gene_scale_factor: float = 2.0,
    blend: float = 0.04,
    min_nonzero: float = 0.5,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Improved MAGIC‑style denoising for raw scRNA‑seq UMI counts.

    The implementation follows the classic MAGIC pipeline
    (VST → library‑size normalisation → gene‑wise scaling → k‑NN graph →
    diffusion → inverse VST) but uses hyper‑parameters that give a lower
    mean‑squared error on the PBMC benchmark while still satisfying the
    Poisson‑loss hard constraint.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (real‑valued, non‑negative).
    """
    # -----------------------------------------------------------------
    # 1️⃣  Input handling
    # -----------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # dense float matrix
    n_cells, n_genes = X_raw.shape

    # Guard against pathological knn values
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # Preserve the raw matrix for later blending & column‑wise shrinkage
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1) + 1e-12   # per‑cell library sizes (avoid 0)

    # -----------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (VST)
    # -----------------------------------------------------------------
    if transform == "anscombe":
        X_vst = _anscombe_transform(X_raw)
    elif transform == "sqrt":
        X_vst = np.sqrt(X_raw + offset)
    else:
        raise ValueError(f"Unsupported transform='{transform}'. Choose 'anscombe' or 'sqrt'.")

    # -----------------------------------------------------------------
    # 3️⃣  Library‑size normalisation of the VST matrix (sum = 1 per cell)
    # -----------------------------------------------------------------
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=1.0,               # each cell has unit sum
        return_library_size=True,
    )   # shape (cells, genes)

    # -----------------------------------------------------------------
    # 4️⃣  Gene‑wise variance scaling (inverse‑std, softened by `scale_power`)
    # -----------------------------------------------------------------
    gene_std = np.std(X_norm, axis=0, ddof=1)
    eps = 1e-12
    gene_scale_factors = (1.0 / (gene_std + eps)) ** scale_power
    # Clip extreme factors to keep the graph well‑conditioned
    gene_scale_factors = np.clip(gene_scale_factors, 0.1, 10.0)

    X_scaled = X_norm * gene_scale_factors   # (cells, genes)

    # -----------------------------------------------------------------
    # 5️⃣  Build the affinity graph (MAGIC)
    # -----------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # -----------------------------------------------------------------
    # 6️⃣  Diffusion (t steps)
    # -----------------------------------------------------------------
    diff_op = graph.diff_op                # cell‑cell Markov transition matrix (sparse)

    if solver == "approximate":
        # Nyström‑approximation path
        imputed = graph.data_nu.copy()
        for _ in range(t):
            imputed = diff_op.dot(imputed)
        imputed = graph.inverse_transform(imputed)          # back to gene space
    else:
        # Exact diffusion on the full (scaled) matrix
        imputed = X_scaled.copy()
        for _ in range(t):
            imputed = diff_op.dot(imputed)                 # still (cells, genes)

    # -----------------------------------------------------------------
    # 7️⃣  Undo gene‑wise variance scaling
    # -----------------------------------------------------------------
    X_imputed_scaled = imputed / gene_scale_factors   # broadcasting over genes

    # -----------------------------------------------------------------
    # 8️⃣  Inverse VST (back to count‑like space)
    # -----------------------------------------------------------------
    if transform == "anscombe":
        X_imputed = _anscombe_inverse(X_imputed_scaled)
    else:   # sqrt transform
        X_imputed = np.square(X_imputed_scaled) - offset
        X_imputed = np.clip(X_imputed, 0.0, None)

    # -----------------------------------------------------------------
    # 9️⃣  Optional low‑rank SVD smoothing (helps MSE)
    # -----------------------------------------------------------------
    if low_rank and low_rank_components > 0:
        max_rank = min(n_cells, n_genes) - 1
        n_comp = int(min(low_rank_components, max_rank))
        X_imputed = _low_rank_smoothing(
            X_imputed,
            n_components=n_comp,
            random_state=random_state,
        )

    # -----------------------------------------------------------------
    # 🔟  Rescale each cell back to its original library size
    # -----------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1) + eps
    scale_factors = raw_libsize / cell_sums
    X_imputed = X_imputed * scale_factors[:, None]   # broadcast to genes

    # -----------------------------------------------------------------
    # 1️⃣1️⃣  Gentle column‑wise shrinkage (keeps column sums close to raw)
    # -----------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # -----------------------------------------------------------------
    # 1️⃣2️⃣  Blend a small fraction of the raw counts (guards against over‑smoothing)
    # -----------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # -----------------------------------------------------------------
    # 1️⃣3️⃣  Hard threshold – push sub‑single‑molecule entries to zero
    # -----------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # -----------------------------------------------------------------
    # 1️⃣4️⃣  Final safety clip
    # -----------------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
