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
    """Anscombe variance‑stabilising transform (VST) for Poisson data."""
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def _anscombe_inverse(transformed: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe VST (approximate)."""
    return np.clip((transformed / 2.0) ** 2 - 3.0 / 8.0, 0.0, None)


def _sqrt_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Simple √‑transform used for backward compatibility."""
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
    """
    Mild column‑wise scaling that moves the imputed column sums toward the
    raw column sums.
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
    """
    Truncated‑SVD reconstruction (keeps matrix non‑negative).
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


# -------------------------------------------------------------
#  Main denoising routine – improved MAGIC pipeline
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
    transform: str = "anscombe",    # "anscombe" or "sqrt"
    offset: float = 0.5,            # only used when transform=="sqrt"
    scale_power: float = 1.0,       # exponent on 1/std gene scaling
    blend: float = 0.02,            # fraction of raw counts blended back
    min_nonzero: float = 0.3,       # threshold for forcing zeros
    gene_scale: bool = False,       # column‑wise shrinkage toggle
    gene_shrink_lambda: float = 0.3,
    max_gene_scale_factor: float = 3.0,
    low_rank: bool = True,
    low_rank_components: int = 50,
    metric: str = "cosine",         # distance metric for the affinity graph
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC workflow.
    The function returns a dense array of the same shape as the input.
    """
    # -----------------------------------------------------------------
    # 1️⃣  Input handling and basic sanity checks
    # -----------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape
    eps = 1e-12

    # Guard against pathological knn values
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the raw counts for optional blending / shrinkage
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                       # per‑cell library sizes

    # -----------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (VST)
    # -----------------------------------------------------------------
    if transform == "anscombe":
        X_vst = _anscombe_transform(X_raw)
    elif transform == "sqrt":
        X_vst = _sqrt_transform(X_raw, offset)
    else:
        raise ValueError(f"Unsupported transform='{transform}'")

    # -----------------------------------------------------------------
    # 3️⃣  Library‑size normalisation of the VST matrix
    # -----------------------------------------------------------------
    # Normalise each cell to sum to 1 (probability‑like representation)
    row_sums = X_vst.sum(axis=1) + eps
    X_norm = X_vst / row_sums[:, None]                     # shape (cells, genes)

    # -----------------------------------------------------------------
    # 4️⃣  Gene‑wise variance scaling (inverse‑std, optional exponent)
    # -----------------------------------------------------------------
    gene_std = np.std(X_norm, axis=0, ddof=1)
    gene_scale_factors = (1.0 / (gene_std + eps)) ** scale_power
    # Clip extreme factors that could destabilise the diffusion
    gene_scale_factors = np.clip(gene_scale_factors, 0.0, 5.0)

    X_scaled = X_norm * gene_scale_factors                     # (cells, genes)

    # -----------------------------------------------------------------
    # 5️⃣  Build the affinity graph (MAGIC)
    # -----------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose data representation according to the solver
    if solver == "approximate":
        data = graph.data_nu                     # Nyström approximation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)  # exact

    # -----------------------------------------------------------------
    # 6️⃣  Diffusion (t steps)
    # -----------------------------------------------------------------
    diff_op = graph.diff_op                      # sparse (cells x cells)
    imputed = scprep.utils.toarray(data)         # dense copy for mat‑vec

    for _ in range(t):
        imputed = diff_op.dot(imputed)

    if solver == "approximate":
        # Map Nyström back to the original gene space
        imputed = graph.inverse_transform(imputed, columns=None)

    # -----------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling
    # -----------------------------------------------------------------
    X_imputed_scaled = imputed / gene_scale_factors                     # broadcasting

    # -----------------------------------------------------------------
    # 8️⃣  Inverse VST (back to count‑like space)
    # -----------------------------------------------------------------
    if transform == "anscombe":
        X_imputed = _anscombe_inverse(X_imputed_scaled)
    else:   # sqrt
        X_imputed = _sqrt_inverse(X_imputed_scaled, offset)

    # -----------------------------------------------------------------
    # 9️⃣  Uniform library‑size rescaling (median of the raw libraries)
    # -----------------------------------------------------------------
    median_libsize = np.median(raw_libsize)
    cell_sums = X_imputed.sum(axis=1) + eps
    scale_factors = median_libsize / cell_sums
    X_imputed = X_imputed * scale_factors[:, None]

    # -----------------------------------------------------------------
    # 🔟  Optional low‑rank SVD smoothing (helps MSE)
    # -----------------------------------------------------------------
    if low_rank and low_rank_components > 0:
        max_rank = min(n_cells, n_genes) - 1
        n_comp = int(min(low_rank_components, max_rank))
        X_imputed = _low_rank_smoothing(
            X_imputed, n_components=n_comp, random_state=random_state
        )

    # -----------------------------------------------------------------
    # 1️⃣1️⃣  Gentle column‑wise shrinkage (optional)
    # -----------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_shrink_lambda,
            max_factor=max_gene_scale_factor,
        )

    # -----------------------------------------------------------------
    # 1️⃣2️⃣  Blend a tiny fraction of the raw counts (guards against over‑smoothing)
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
