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

    x ≈ ( y / 2 )**2 - 3/8
    """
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


# -------------------------------------------------------------
#  Main denoising routine
# -------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "exact",          # "exact" or "approximate"
    decay: float = 0.6,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    transform: str = "anscombe",    # "anscombe" or "sqrt"
    offset: float = 0.5,            # only used when transform=="sqrt"
    scale_power: float = 0.85,      # exponent on 1/std gene scaling
    blend: float = 0.02,            # global raw‑mixing after everything
    min_nonzero: float = 0.5,       # values < this are forced to zero
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.5, # strength of column‑shrinkage
    max_gene_scale_factor: float = 3.0,
    low_rank: bool = True,
    low_rank_components: int | None = None,
    detection_thresh: float = 0.01, # genes detected below this fraction stay raw
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The algorithm follows the proven “reverse‑normalisation’’ order (diffuse in
    count‑space, then normalise) and adds a detection‑aware gene‑wise blend,
    stronger column‑shrinkage and optional low‑rank post‑processing.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI (or read) counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).

    transform : {"anscombe", "sqrt"}
        Variance‑stabilising transform applied before graph construction.

    offset : float
        Offset for the √‑transform (ignored if ``transform`` == "anscombe").

    scale_power : float, default 0.85
        Exponent applied to the inverse‑standard‑deviation gene scaling.

    blend : float ∈ [0, 1], default 0.02
        Global fraction of the raw matrix mixed back into the final result.

    min_nonzero : float, default 0.5
        Values below this threshold are set to zero (helps Poisson loss).

    gene_scale, gene_scale_lambda, max_gene_scale_factor
        Column‑wise shrinkage after diffusion (keeps gene totals close to raw).

    low_rank, low_rank_components
        Optional Truncated‑SVD smoothing after diffusion.

    detection_thresh : float, default 0.01
        Genes detected in a smaller fraction of cells than this value are
        blended more heavily towards the raw counts.

    verbose : bool, default False
        If ``True`` prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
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
        knn_max = knn * 3

    # Store the original matrix for later blending / shrinking
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                     # per‑cell library sizes

    # -------------------------------------------------------------
    # 2️⃣  Gene‑detection aware blending weights (computed once)
    # -------------------------------------------------------------
    # Fraction of cells in which each gene is detected
    gene_detection = np.mean(X_raw > 0, axis=0)  # shape (genes,)
    # Soft weight: genes with low detection stay close to raw
    gene_blend_weight = np.clip(gene_detection / detection_thresh, 0.0, 1.0)
    # Ensure a column vector for broadcasting later
    gene_blend_weight = gene_blend_weight[np.newaxis, :]   # (1, genes)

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
    # 4️⃣  Library‑size normalisation of the VST matrix (unit‑sum)
    # -------------------------------------------------------------
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # shape (cells, genes) → each row sums to 1

    # -------------------------------------------------------------
    # 5️⃣  Gene‑wise variance scaling (inverse‑std, softened by scale_power)
    # -------------------------------------------------------------
    gene_std = np.std(X_norm, axis=0, ddof=1)
    eps = 1e-12
    gene_scale_factors = (1.0 / (gene_std + eps)) ** scale_power
    gene_scale_factors = np.clip(gene_scale_factors, 0.0, 10.0)   # protect outliers
    X_scaled = X_norm * gene_scale_factors   # broadcasting (cells, genes)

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

    # Choose representation depending on the solver
    if solver == "approximate":
        data = graph.data_nu                     # Nyström approximation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)  # exact representation

    # -------------------------------------------------------------
    # 7️⃣  Diffusion (t steps)
    # -------------------------------------------------------------
    diff_op = graph.diff_op                      # cell‑cell transition matrix (sparse)
    imputed = scprep.utils.toarray(data)         # dense copy for multiplication
    for _ in range(t):
        imputed = diff_op.dot(imputed)

    if solver == "approximate":
        # Map Nyström back to the original gene space
        imputed = graph.inverse_transform(imputed, columns=None)

    # -------------------------------------------------------------
    # 8️⃣  Undo gene‑wise variance scaling
    # -------------------------------------------------------------
    X_imputed_scaled = imputed / gene_scale_factors   # broadcasting

    # -------------------------------------------------------------
    # 9️⃣  Inverse VST (back to count‑like space)
    # -------------------------------------------------------------
    if transform == "anscombe":
        X_imputed = _anscombe_inverse(X_imputed_scaled)
    else:   # sqrt
        X_imputed = _sqrt_inverse(X_imputed_scaled, offset)

    # -------------------------------------------------------------
    # 1️⃣0️⃣  Optional low‑rank SVD smoothing (helps MSE)
    # -------------------------------------------------------------
    if low_rank:
        if low_rank_components is None:
            # Heuristic: at most 50 components, never more than half the smaller axis
            max_possible = min(n_cells, n_genes) // 2
            low_rank_components = min(50, max_possible)
        X_imputed = _low_rank_smoothing(
            X_imputed,
            n_components=low_rank_components,
            random_state=random_state,
        )

    # -------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑detection aware blending (raw ↔ imputed per‑gene)
    # -------------------------------------------------------------
    # Blend each gene according to how often it is observed.
    # Genes that are rarely detected stay close to the raw counts.
    X_imputed = X_imputed * gene_blend_weight + X_original * (1.0 - gene_blend_weight)

    # -------------------------------------------------------------
    # 1️⃣2️⃣  Rescale each cell back to its original library size
    # -------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed.sum(axis=1) + eps
    scale_factors = raw_libsize / cell_sums
    X_imputed = X_imputed * scale_factors[:, None]   # broadcast to genes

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
    # 1️⃣4️⃣  Global raw‑mixing (very light)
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
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
