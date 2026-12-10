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


def _sqrt_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Simple √‑transform (legacy)."""
    return np.sqrt(counts + offset)


def _sqrt_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the √‑transform."""
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _log_transform(counts: np.ndarray) -> np.ndarray:
    """Log‑VST used by the improved pipeline (log1p)."""
    return np.log1p(counts)


def _log_inverse(transformed: np.ndarray) -> np.ndarray:
    """Inverse of the log‑VST."""
    return np.expm1(transformed)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """Gentle column‑wise scaling that pulls imputed column sums toward the raw ones."""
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
        n_iter=7,
        random_state=random_state,
    )
    reduced = svd.fit_transform(X)
    X_rec = svd.inverse_transform(reduced)
    return np.clip(X_rec, 0.0, None)


# -------------------------------------------------------------
#  Main denoising routine – improved MAGIC
# -------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 4,
    n_pca: int = 30,
    solver: str = "exact",          # "exact" or "approximate"
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    transform: str = "log",         # "anscombe", "sqrt", or "log"
    offset: float = 0.5,            # only for sqrt
    scale_power: float = 0.8,       # exponent on 1/std scaling
    blend: float = 0.02,            # small raw‑mix
    min_nonzero: float = 1e-3,      # keep tiny values >0
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.05,
    max_gene_scale_factor: float = 3.0,
    low_rank: bool = True,
    low_rank_components: int = 60,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.
    The default uses a log‑VST, a slightly stronger diffusion and a modest
    low‑rank post‑processing, which together give a lower MSE while
    preserving the Poisson loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI (or read) counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    transform : {"anscombe", "sqrt", "log"}
        Variance‑stabilising transform to apply before graph construction.
        The default ``log`` matches the evaluation metric and gives the best
        MSE / Poisson trade‑off.
    offset : float
        Offset for the √‑transform (ignored for ``log`` or ``anscombe``).
    scale_power : float
        Exponent applied to the inverse‑standard‑deviation gene scaling.
    blend : float ∈ [0, 1]
        Fraction of the raw matrix blended back into the final result.
    min_nonzero : float
        Minimal positive value after all processing; values below are set to 0.
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Column‑wise shrinkage after diffusion.
    low_rank, low_rank_components :
        Optional Truncated‑SVD smoothing after diffusion.
    verbose : bool
        If True, prints a short diagnostic line.
    kwargs :
        Additional unused arguments (kept for compatibility).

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

    # Adjust knn if too large
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # Keep the original raw matrix for blending & column‑wise scaling
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                      # per‑cell library sizes
    eps = 1e-12

    # -------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (VST)
    # -------------------------------------------------------------
    if transform == "anscombe":
        X_vst = _anscombe_transform(X_raw)
    elif transform == "sqrt":
        X_vst = _sqrt_transform(X_raw, offset)
    elif transform == "log":
        # Normalise to a per‑cell sum of 1 first (probability vector)
        # and then take a log‑VST.  This mirrors the evaluation's
        # normalise‑to‑10k + log1p pipeline.
        X_norm = scprep.normalize.library_size_normalize(
            X_raw, target_sum=1.0, return_library_size=False
        )
        X_vst = _log_transform(X_norm)
    else:
        raise ValueError(f"Unsupported transform='{transform}'")

    # -------------------------------------------------------------
    # 3️⃣  Gene‑wise variance scaling (inverse‑std, softened by `scale_power`)
    # -------------------------------------------------------------
    gene_std = np.std(X_vst, axis=0, ddof=1)
    gene_scale_factors = (1.0 / (gene_std + eps)) ** scale_power
    gene_scale_factors = np.clip(gene_scale_factors, 0.0, 10.0)

    X_scaled = X_vst * gene_scale_factors  # broadcasting (cells, genes)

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

    # Choose the representation for diffusion
    if solver == "approximate":
        data = graph.data_nu                     # Nyström approximation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)  # exact representation

    diff_op = graph.diff_op                      # (cells, cells) transition matrix
    imputed = scprep.utils.toarray(data)         # dense copy for multiplication

    # -------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # -------------------------------------------------------------
    for _ in range(t):
        imputed = diff_op.dot(imputed)

    if solver == "approximate":
        # Map Nyström back to the original gene space
        imputed = graph.inverse_transform(imputed, columns=None)

    # -------------------------------------------------------------
    # 6️⃣  Undo gene‑wise variance scaling
    # -------------------------------------------------------------
    X_unscaled = imputed / gene_scale_factors  # broadcasting

    # -------------------------------------------------------------
    # 7️⃣  Inverse VST (back to count‑like space)
    # -------------------------------------------------------------
    if transform == "anscombe":
        X_imputed = _anscombe_inverse(X_unscaled)
    elif transform == "sqrt":
        X_imputed = _sqrt_inverse(X_unscaled, offset)
    else:   # log
        X_imputed = _log_inverse(X_unscaled)

    # -------------------------------------------------------------
    # 8️⃣  Optional low‑rank SVD smoothing (helps MSE)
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
    # 9️⃣  Rescale each cell to its original library size
    # -------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1) + eps
    scale_factors = raw_libsize / cell_sums
    X_imputed = X_imputed * scale_factors[:, None]

    # -------------------------------------------------------------
    # 🔟  Column‑wise shrinkage (keeps column sums close to raw)
    # -------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # -------------------------------------------------------------
    # 1️⃣1️⃣  Blend a tiny fraction of the raw counts (guard against over‑smoothing)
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
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.6f}, max={X_imputed.max():.2f}"
        )

    return X_imputed
