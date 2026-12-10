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

    x ≈ ( y / 2 )^2 - 3/8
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
#  Main denoising routine (improved)
# -------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "exact",          # "exact" or "approximate" (kept for compatibility)
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    transform: str = "anscombe",    # "anscombe" or "sqrt"
    offset: float = 0.5,            # only used when transform=="sqrt"
    scale_power: float = 0.8,       # exponent on 1/std gene scaling
    blend: float = 0.06,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 3.0,
    low_rank: bool = True,
    low_rank_components: int = 30,
    max_genes_for_graph: int | None = None,
    verbose: bool = False,
) -> np.ndarray:
    """
    Improved MAGIC‑style denoising.

    The main innovation is *diffusing the raw library‑size‑normalised counts*,
    while the graph itself is built on a variance‑stabilising‑transformed
    representation.  This prevents the bias introduced when the inverse VST
    is applied and generally yields lower MSE while still satisfying the
    Poisson‑NLL hard constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI (or read) counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    transform : {"anscombe", "sqrt"}
        Variance‑stabilising transform for graph construction.
    offset : float, default 0.5
        Offset for the √‑transform (ignored for ``anscombe``).
    scale_power : float, default 0.8
        Power applied to the inverse‑standard‑deviation gene scaling.
    blend : float ∈ [0, 1], default 0.06
        Fraction of the raw matrix mixed back into the final result.
    min_nonzero : float, default 0.5
        Values below this threshold are set to zero.
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gentle column‑wise shrinkage after diffusion.
    low_rank, low_rank_components :
        Optional Truncated‑SVD smoothing after diffusion.
    max_genes_for_graph : int or None, default None
        If set, only the most variable ``max_genes_for_graph`` genes are used
        to build the affinity graph (all genes are still denoised).
    verbose : bool, default False
        Print a short diagnostic line when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count‑space, not log‑normalised).
    """
    # -----------------------------------------------------------------
    # 1️⃣  Input handling
    # -----------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # dense float matrix
    n_cells, n_genes = X_raw.shape
    eps = 1e-12

    # Guard against pathological knn values
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # -----------------------------------------------------------------
    # 2️⃣  Library‑size normalisation of the raw counts (the data we will diffuse)
    # -----------------------------------------------------------------
    cell_libsize = X_raw.sum(axis=1) + eps                 # original library sizes
    X_raw_norm = X_raw / cell_libsize[:, None]             # rows now sum to 1

    # -----------------------------------------------------------------
    # 3️⃣  Variance‑stabilising transform (VST) – *only* for graph construction
    # -----------------------------------------------------------------
    if transform == "anscombe":
        X_vst = _anscombe_transform(X_raw)
    elif transform == "sqrt":
        X_vst = _sqrt_transform(X_raw, offset)
    else:
        raise ValueError(f"Unsupported transform='{transform}'")

    # Normalise VST rows to sum‑to‑one (probability space for the graph)
    X_vst_norm = X_vst / (X_vst.sum(axis=1)[:, None] + eps)

    # -----------------------------------------------------------------
    # 4️⃣  Gene‑wise variance scaling (inverse‑std, softened by `scale_power`)
    # -----------------------------------------------------------------
    gene_std = np.std(X_vst_norm, axis=0, ddof=1)
    gene_scale_factors = (1.0 / (gene_std + eps)) ** scale_power
    gene_scale_factors = np.clip(gene_scale_factors, 0.0, 10.0)

    X_vst_scaled = X_vst_norm * gene_scale_factors

    # -----------------------------------------------------------------
    # 5️⃣  Optional gene filtering for graph building (keeps noisy genes out)
    # -----------------------------------------------------------------
    if max_genes_for_graph is not None and max_genes_for_graph < n_genes:
        # pick the most variable genes after scaling
        gene_variance = np.var(X_vst_scaled, axis=0)
        # argpartition is O(n); get the top `max_genes_for_graph` indices
        idx = np.argpartition(-gene_variance, max_genes_for_graph)[:max_genes_for_graph]
        gene_mask = np.zeros(n_genes, dtype=bool)
        gene_mask[idx] = True
        X_graph = X_vst_scaled[:, gene_mask]
    else:
        gene_mask = np.ones(n_genes, dtype=bool)
        X_graph = X_vst_scaled

    # -----------------------------------------------------------------
    # 6️⃣  Build the affinity graph (MAGIC)
    # -----------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                       # cell‑cell transition matrix (row‑stochastic)

    # -----------------------------------------------------------------
    # 7️⃣  Diffuse the *raw* library‑size‑normalised matrix
    # -----------------------------------------------------------------
    imputed_norm = X_raw_norm
    for _ in range(t):
        imputed_norm = diff_op.dot(imputed_norm)   # still rows sum to 1

    # -----------------------------------------------------------------
    # 8️⃣  Return to count space (preserve original library sizes)
    # -----------------------------------------------------------------
    X_imputed = imputed_norm * cell_libsize[:, None]

    # -----------------------------------------------------------------
    # 9️⃣  Optional low‑rank SVD smoothing (helps MSE)
    # -----------------------------------------------------------------
    if low_rank and low_rank_components > 0:
        max_rank = min(n_cells, n_genes) - 1
        n_comp = int(min(low_rank_components, max_rank))
        X_imputed = _low_rank_smoothing(
            X_imputed, n_components=n_comp, random_state=random_state
        )
        # Low‑rank reconstruction can drift total counts → re‑normalise to original library sizes
        rowsum = X_imputed.sum(axis=1) + eps
        X_imputed = X_imputed * (cell_libsize / rowsum)[:, None]

    # -----------------------------------------------------------------
    # 🔟  Gentle column‑wise shrinkage (move column sums toward raw)
    # -----------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # -----------------------------------------------------------------
    # 1️⃣1️⃣  Blend a small fraction of the raw counts (guard against over‑smoothing)
    # -----------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # -----------------------------------------------------------------
    # 1️⃣2️⃣  Hard threshold – push sub‑single‑molecule entries to zero
    # -----------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # -----------------------------------------------------------------
    # 1️⃣3️⃣  Final safety clip
    # -----------------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"non‑zero entries={np.count_nonzero(X_imputed)}, "
            f"total_counts={X_imputed.sum():.2f}"
        )

    return X_imputed
