import numpy as np
import scprep
import graphtools
import scipy.sparse as sp


# ----------------------------------------------------------------------
# Helper transforms
# ----------------------------------------------------------------------
def _sqrt_log_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Variance‑stabilising transform:  sqrt(x + offset)  →  log1p(·).

    Using a log after the square‑root further compresses large values but
    preserves the exact inverse (see `_sqrt_log_inverse`).  The offset can be
    zero – zero counts remain exactly zero after the inverse transform.
    """
    return np.log1p(np.sqrt(counts + offset))


def _sqrt_log_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of ``_sqrt_log_transform``:
        x = (exp(y) – 1)² – offset
    """
    # expm1 is more accurate for small y
    return np.square(np.expm1(transformed)) - offset


# ----------------------------------------------------------------------
# Gene‑wise scaling utilities
# ----------------------------------------------------------------------
def _gene_scaling_factors(matrix: np.ndarray,
                         shrink: float = 0.0,
                         max_factor: float = 10.0,
                         eps: float = 1e-12) -> np.ndarray:
    """
    Compute per‑gene inverse‑standard‑deviation factors.
    An optional ``shrink`` term interpolates the factors toward 1.0.
    """
    std = np.std(matrix, axis=0, ddof=1)
    factors = 1.0 / (std + eps)
    # shrink towards 1.0 (no scaling) – useful when the user wants a milder
    # correction.
    factors = 1.0 + shrink * (factors - 1.0)
    return np.clip(factors, 0, max_factor)


def _apply_gene_scale(matrix: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """Element‑wise column scaling."""
    return matrix * factors


def _gene_shrink_scaling(original: np.ndarray,
                         imputed: np.ndarray,
                         shrink: float,
                         max_factor: float) -> np.ndarray:
    """
    Gentle column‑wise shrinkage that pushes the column sums of ``imputed``
    towards those of ``original``.  ``shrink`` interpolates between “no
    correction’’ (0) and “full correction’’ (1).  ``max_factor`` caps
    amplification/attenuation.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 2,
    n_pca: int | None = None,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.0,
    blend: float = 0.01,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.5,
    max_gene_scale_factor: float = 2.0,
    metric: str = "cosine",
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The pipeline follows the *reversed‑normalisation* principle that is known
    to give excellent Poisson loss:

    1.  Variance‑stabilising sqrt + log1p transform **before** any library‑size
        normalisation.
    2.  Row‑wise library‑size normalisation (sum = 1 for each cell).
    3.  Gene‑wise inverse‑std scaling to equalise feature influence.
    4.  Construction of a k‑NN affinity graph (default cosine metric).
    5.  Diffusion for ``t`` steps (default 2) using the Markov operator.
    6.  Undo gene scaling, inverse VST, and finally restore each cell to its
        original library size.
    7.  Light column‑wise shrinkage, tiny blending of the raw matrix and a
        hard threshold on sub‑single‑molecule entries.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    offset : float, default 0.0
        Offset added before the sqrt in the VST; ``0.0`` keeps zeros exactly zero.
    blend : float in [0, 1], default 0.01
        Fraction of the original raw matrix mixed back into the final result.
    min_nonzero : float, default 0.5
        Values below this threshold are set to exactly zero (helps Poisson loss).
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Mild column‑wise shrinkage that keeps gene totals close to the raw data.
    metric : str, default "cosine"
        Distance metric handed to ``graphtools.Graph``.
    verbose : bool, default False
        If true, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in the original count space).
    """
    # --------------------------------------------------------------
    # 0️⃣  Input handling
    # --------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)          # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # ``knn`` cannot be larger than the number of cells – 1
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy for optional blending
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)   # per‑cell library sizes

    # --------------------------------------------------------------
    # 1️⃣  VST (sqrt + log1p) – performed on raw counts
    # --------------------------------------------------------------
    X_tf = _sqrt_log_transform(X_raw, offset)               # (cells, genes)

    # --------------------------------------------------------------
    # 2️⃣  Row‑wise library‑size normalisation (each cell → sum = 1)
    # --------------------------------------------------------------
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_tf, rescale=1.0, return_library_size=True
    )                                                       # shape (cells, genes)

    # --------------------------------------------------------------
    # 3️⃣  Gene‑wise variance normalisation (inverse‑std scaling)
    # --------------------------------------------------------------
    gene_factors = _gene_scaling_factors(X_norm,
                                         shrink=0.0,
                                         max_factor=10.0)
    X_scaled = _apply_gene_scale(X_norm, gene_factors)     # (cells, genes)

    # --------------------------------------------------------------
    # 4️⃣  Build the affinity graph
    # --------------------------------------------------------------
    if n_pca is None:
        # A modest number of PCs works well for most PBMC‑sized data
        n_pca = min(30, n_genes)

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

    # --------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # --------------------------------------------------------------
    # ``solver`` decides whether we work with the Nyström approximation
    # or the exact data matrix.
    if solver == "approximate":
        data = graph.data_nu          # low‑rank Nyström basis
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op          # sparse Markov matrix
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    if solver == "approximate":
        # Map the Nyström‑imputed low‑dim representation back to the full space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------------
    # 6️⃣  Undo gene‑wise scaling
    # --------------------------------------------------------------
    X_imputed_scaled = data_imputed / gene_factors

    # --------------------------------------------------------------
    # 7️⃣  Inverse VST – back to a count‑like scale
    # --------------------------------------------------------------
    X_imputed = _sqrt_log_inverse(X_imputed_scaled, offset)

    # --------------------------------------------------------------
    # 8️⃣  Rescale each cell to its original library size
    # --------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed.sum(axis=1)
    scale_factors = raw_libsize / (cell_sums + eps)
    X_imputed = X_imputed * scale_factors[:, None]

    # --------------------------------------------------------------
    # 9️⃣  Optional mild column‑wise shrinkage
    # --------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # --------------------------------------------------------------
    # 🔟  Blend a tiny fraction of the raw matrix (protects against
    #     over‑smoothing)
    # --------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – force sub‑single‑molecule entries to zero
    # --------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Numerical safety
    # --------------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={X_imputed.sum():.2f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.3f}"
        )

    return X_imputed
