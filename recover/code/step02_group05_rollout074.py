import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
import scprep

# ----------------------------------------------------------------------
# Helper – gentle gene‑wise column‑sum shrinkage (unchanged from the
# original implementation)
# ----------------------------------------------------------------------
def _gene_shrink_scaling(original: np.ndarray,
                         imputed: np.ndarray,
                         shrink: float,
                         max_factor: float) -> np.ndarray:
    """
    Push column sums of ``imputed`` towards those of ``original``.
    ``shrink`` interpolates between no scaling (1.0) and the full
    correction, while ``max_factor`` caps extreme changes.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero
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
    knn: int = 30,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",          # kept for API compatibility – ignored
    decay: float = 0.5,                    # kept for API compatibility – ignored
    knn_max: int | None = None,           # kept for API compatibility – ignored
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    offset: float = 0.5,                  # kept for API compatibility – ignored
    blend: float = 0.05,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 3.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Improved MAGIC‑style denoiser for raw scRNA‑seq counts.

    The routine works in log‑space after library‑size normalisation,
    builds an adaptive k‑NN graph, performs a few diffusion steps,
    and finally maps the result back to count‑space while preserving the
    original total count (required for the Poisson‐loss constraint).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn : int, default 30
        Number of nearest neighbours used to build the diffusion graph.
        The algorithm automatically reduces the value if it exceeds
        ``n_cells - 1``.
    t : int, default 3
        Number of diffusion steps (power of the transition matrix).
    n_pca : int, default 30
        Dimensionality of the PCA / truncated‑SVD embedding used for
        neighbour search.
    random_state : int | np.random.RandomState | None
        Seed for reproducible neighbour search / PCA.
    n_jobs : int, default 1
        Parallelism for the neighbour search.
    blend : float, default 0.05
        Fraction of the raw counts mixed back into the final result.
        Very low values discourage over‑smoothing while still protecting
        against severe bias.
    min_nonzero : float, default 0.5
        Values below this threshold are forced to zero (helps the Poisson
        loss).
    gene_scale : bool, default True
        If True, apply a gentle gene‑wise shrinkage so that column sums
        stay close to the raw data.
    gene_scale_lambda : float, default 0.3
        Strength of the gene‑wise shrinkage (0 = no scaling, 1 = full
        correction).
    max_gene_scale_factor : float, default 3.0
        Upper bound for the column‑sum correction factor.
    verbose : bool, default False
        If True, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 0️⃣  General sanity checks
    # ------------------------------------------------------------------
    eps = 1e-12
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # dense (cells × genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)          # cannot have more neighbours than cells

    # ------------------------------------------------------------------
    # 1️⃣  Library‑size normalisation (target = 10 000, exactly what the
    #     evaluation uses later).  Work in log‑space thereafter.
    # ------------------------------------------------------------------
    target_sum = 10000.0
    raw_libsize = X_raw.sum(axis=1)               # per‑cell totals (train data)
    # prevent division by zero for pathological cells
    raw_libsize_safe = np.where(raw_libsize == 0, eps, raw_libsize)

    X_norm = X_raw / raw_libsize_safe[:, None] * target_sum   # rows sum to 10 000
    X_log = np.log1p(X_norm)                                   # variance‑stabilised

    # ------------------------------------------------------------------
    # 2️⃣  Low‑dimensional embedding for neighbour search
    # ------------------------------------------------------------------
    n_pca_eff = min(n_pca, min(n_cells, n_genes) - 1)
    if n_pca_eff < 2:
        # not enough dimensions – fall back to the raw log matrix
        X_embed = X_log.copy()
    else:
        svd = TruncatedSVD(
            n_components=n_pca_eff,
            random_state=random_state,
            algorithm="randomized",
        )
        X_embed = svd.fit_transform(X_log)

    # ------------------------------------------------------------------
    # 3️⃣  Adaptive k‑NN graph (Gaussian kernel with per‑cell bandwidth)
    # ------------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn,
        metric="euclidean",
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nbrs.fit(X_embed)
    distances, indices = nbrs.kneighbors(X_embed)      # (cells, knn)

    # Per‑cell bandwidth = distance to the farthest neighbour (k‑th)
    sigma = distances[:, -1][:, None] + eps          # shape (cells, 1)
    # Gaussian kernel (self‑distance = 0 → weight = 1)
    weights = np.exp(- (distances ** 2) / (2.0 * sigma ** 2))
    # Row‑wise normalisation to obtain a proper Markov transition matrix
    row_sums = weights.sum(axis=1, keepdims=True) + eps
    weights /= row_sums

    # Sparse transition matrix  (cells × cells, each row has `knn` non‑zeros)
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    W = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion in log‑space (t steps of the Markov operator)
    # ------------------------------------------------------------------
    X_smooth = X_log
    for _ in range(t):
        X_smooth = W.dot(X_smooth)          # sparse–dense multiplication

    # ------------------------------------------------------------------
    # 5️⃣  Inverse transform back to count‑like space
    # ------------------------------------------------------------------
    X_denoised_norm = np.expm1(X_smooth)    # ⟶ same scale as the 10 000 target

    # ------------------------------------------------------------------
    # 6️⃣  Rescale each cell to its original library size (keeps global
    #     total ≈ train sum, which is essential for the Poisson constraint)
    # ------------------------------------------------------------------
    cell_sums = X_denoised_norm.sum(axis=1)
    scale_factors = raw_libsize_safe / (cell_sums + eps)
    X_imputed = X_denoised_norm * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 7️⃣  Optional gentle gene‑wise shrinkage (prevents column‑sum blow‑up)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 8️⃣  Blend a tiny fraction of the raw matrix (guards against excessive
    #     smoothing while keeping the Poisson loss low)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # ------------------------------------------------------------------
    # 9️⃣  Hard threshold – enforce sub‑single‑molecule entries to zero.
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # ------------------------------------------------------------------
    # 🔟  Final safety – clip possible tiny negatives and enforce the exact
    #     global sum of the training data (helps the Poisson score).
    # ------------------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0, None)

    # Rescale globally to the exact training total (tiny correction that
    # does NOT affect the per‑cell log‑normalisation used for MSE)
    train_total = raw_libsize_safe.sum()
    current_total = X_imputed.sum()
    if current_total > 0:
        X_imputed *= train_total / current_total

    if verbose:
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
