# -------------------------------------------------------------
#  Imports (allowed libraries only)
# -------------------------------------------------------------
import numpy as np
import scprep
import graphtools
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.utils.extmath import safe_sparse_dot

# -------------------------------------------------------------
#  Helper functions – keep them at module level
# -------------------------------------------------------------
def _anscombe_transform(counts: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.
    y = 2 * sqrt(x + offset)

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts (non‑negative).
    offset : float, default 3/8
        Small constant that makes the transform unbiased for low counts.

    Returns
    -------
    np.ndarray
        Transformed data, still non‑negative.
    """
    return 2.0 * np.sqrt(counts + offset)


def _anscombe_inverse(transformed: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Inverse of the Anscombe transform (x = (y/2)^2 – offset), clipped at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Output of ``_anscombe_transform``.
    offset : float, default 3/8
        Offset used in the forward transform.

    Returns
    -------
    np.ndarray
        Approximate integer‑like counts.
    """
    x = np.square(transformed / 2.0) - offset
    return np.clip(x, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.3,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that pushes column sums of ``imputed`` towards those of
    ``original``.  ``shrink`` controls the strength of the correction.

    Parameters
    ----------
    original, imputed : np.ndarray, shape (cells, genes)
        Raw counts and the denoised matrix.
    shrink : float ∈ [0, 1]
        0 → no scaling, 1 → full correction of column sums.
    max_factor : float
        Upper bound for any scaling factor (prevents blow‑ups).

    Returns
    -------
    np.ndarray
        Scaled version of ``imputed``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)
    # Protect against division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)
    return imputed * factor


def _low_rank_smoothing(
    X: np.ndarray,
    n_components: int,
    random_state: int | np.random.RandomState | None = None,
) -> np.ndarray:
    """
    Reconstruct ``X`` from a truncated SVD (TruncatedSVD) to suppress high‑frequency
    noise while keeping the matrix non‑negative.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Matrix to be smoothed (non‑negative entries).
    n_components : int
        Number of singular vectors kept.
    random_state : int or RandomState, optional
        Reproducibility for the randomized SVD algorithm.

    Returns
    -------
    np.ndarray
        Re‑constructed matrix (still non‑negative).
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
    return np.clip(X_rec, 0, None)


# -------------------------------------------------------------
#  Main denoising routine
# -------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # Graph / diffusion hyper‑parameters
    knn: int | None = None,
    t: int = 2,
    n_pca: int | None = None,
    decay: float = 0.5,
    solver: str = "auto",  # "exact", "approximate" or "auto"
    # VST
    offset: float = 3.0 / 8.0,
    # Gene‑wise scaling
    gene_scale: bool = True,
    gene_scale_max: float = 10.0,
    gene_scale_lambda: float = 0.4,
    # Low‑rank smoothing
    low_rank: bool = True,
    low_rank_components: int | None = None,
    # Post‑processing
    blend: float = 0.03,
    min_nonzero: float = 0.0,
    # Misc
    random_state: int | np.random.RandomState | None = 0,
    n_jobs: int = 2,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved,
    variance‑stabilising MAGIC‑style pipeline.

    The function returns a dense ``np.ndarray`` of the same shape as ``X`
    (still in count‑space).  All heavy computations respect the 2‑CPU budget
    and the ~400 s time limit.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI (or read) counts.
    knn, t, n_pca, decay, solver, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters.
    offset :
        Offset for the Anscombe transform (default 3⁄8).
    gene_scale, gene_scale_max, gene_scale_lambda :
        Optional gene‑wise scaling before diffusion.
    low_rank, low_rank_components :
        Light low‑rank (Truncated‑SVD) smoothing after diffusion.
    blend :
        Fraction of the original raw counts mixed back into the final result.
    min_nonzero :
        Threshold below which values are forced to zero (helps Poisson loss).
    verbose :
        Print a short diagnostic line when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input handling & sanity checks
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # ------------------------------------------------------------------
    # 2️⃣  Adaptive defaults
    # ------------------------------------------------------------------
    if knn is None:
        # sqrt‑rule of thumb, bounded to a reasonable range
        knn = max(5, min(30, int(np.sqrt(n_cells))))
    if n_pca is None:
        # keep at most half of the genes, but never more than 50 PCs
        n_pca = min(50, max(5, n_genes // 2))

    # Solver selection – exact for modest data sizes, otherwise approximate
    if solver == "auto":
        solver = "exact" if n_cells <= 5000 else "approximate"
    use_exact = solver == "exact"
    # When we want the exact solution, we must *disable* the Nyström approximation,
    # i.e. do NOT request a PCA subspace for the graph.
    n_pca_graph = None if use_exact else n_pca

    # ------------------------------------------------------------------
    # 3️⃣  Variance‑stabilising (Anscombe) transform + per‑cell normalisation
    # ------------------------------------------------------------------
    X_vst = _anscombe_transform(X_raw, offset=offset)    # (cells, genes)

    # Normalise each cell to unit sum (acts as a “library size” for the VST data)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                    # (cells, genes)

    # ------------------------------------------------------------------
    # 4️⃣  Gene‑wise variance scaling (optional)
    # ------------------------------------------------------------------
    if gene_scale:
        # Standard deviation of each gene (across cells)
        gene_std = np.std(X_norm, axis=0, ddof=1)
        # Use the median of the non‑zero stds as a reference scale
        median_std = np.median(gene_std[gene_std > 0]) if np.any(gene_std > 0) else 1.0
        # Inverse‑std weighting; clip to avoid explosion on ultra‑stable genes
        gene_weights = median_std / (gene_std + 1e-12)
        gene_weights = np.clip(gene_weights, 0, gene_scale_max)
        X_scaled = X_norm * gene_weights
    else:
        X_scaled = X_norm
        gene_weights = None  # placeholder for later un‑scaling

    # ------------------------------------------------------------------
    # 5️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca_graph,
        knn=knn,
        knn_max=knn * 2,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose representation for diffusion:
    #   * exact  – use the full (dense) data matrix
    #   * approx – work with the Nyström‑projected data_nu and later map back
    if use_exact:
        data = scprep.utils.to_array_or_spmatrix(graph.data)
    else:
        data = graph.data_nu

    # ------------------------------------------------------------------
    # 6️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op          # sparse (cells × cells) transition matrix
    imputed = scprep.utils.toarray(data)
    for _ in range(t):
        imputed = diff_op.dot(imputed)

    # If we used the Nyström approximation we must map back to gene space
    if not use_exact:
        imputed = graph.inverse_transform(imputed, columns=None)

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling (if applied)
    # ------------------------------------------------------------------
    if gene_scale:
        # ``gene_weights`` was broadcast over columns → divide element‑wise
        imputed = imputed / gene_weights

    # ------------------------------------------------------------------
    # 8️⃣  Inverse Anscombe transform (back to count‑like space)
    # ------------------------------------------------------------------
    X_imputed = _anscombe_inverse(imputed, offset=offset)
    X_imputed = np.clip(X_imputed, 0, None)   # safety net

    # ------------------------------------------------------------------
    # 9️⃣  Optional low‑rank smoothing (helps MSE)
    # ------------------------------------------------------------------
    if low_rank:
        max_rank = min(n_cells, n_genes) - 1
        if low_rank_components is None:
            n_comp = min(50, max_rank)
        else:
            n_comp = int(min(low_rank_components, max_rank))
        if n_comp > 0:
            X_imputed = _low_rank_smoothing(
                X_imputed, n_components=n_comp, random_state=random_state
            )

    # ------------------------------------------------------------------
    # 🔟  Blend a tiny fraction of the raw counts (protects against over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – sub‑single‑molecule entries to zero (optional)
    # ------------------------------------------------------------------
    if min_nonzero > 0.0:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Final safety clip
    # ------------------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
