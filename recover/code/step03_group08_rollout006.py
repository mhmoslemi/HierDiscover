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
def _ft_transform(counts: np.ndarray) -> np.ndarray:
    """Freeman‑Tukey variance‑stabilising transform.

    y = sqrt(count) + sqrt(count + 1)

    Parameters
    ----------
    counts : array‑like, shape (n_cells, n_genes)
        Raw integer counts (non‑negative).

    Returns
    -------
    np.ndarray
        Transformed matrix, still dense and non‑negative.
    """
    return np.sqrt(counts) + np.sqrt(counts + 1.0)


def _ft_inverse(transformed: np.ndarray) -> np.ndarray:
    """Exact inverse of the Freeman‑Tukey transform.

    For y = sqrt(x) + sqrt(x+1) the inverse is:
        x = ((y**2 - 1)**2) / (4 * y**2)

    Parameters
    ----------
    transformed : np.ndarray
        Matrix after the FT transform.

    Returns
    -------
    np.ndarray
        Approximate integer‑like counts (still float, ≥0).
    """
    # Guard against division by zero (y == 0 never occurs because FT(0)=1)
    eps = np.finfo(transformed.dtype).eps
    y2 = transformed * transformed
    numerator = (y2 - 1.0) ** 2
    denominator = 4.0 * np.maximum(y2, eps)
    return np.clip(numerator / denominator, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """Scale each gene (column) of ``imputed`` towards the column sums of
    ``original``.

    Parameters
    ----------
    original, imputed : np.ndarray, shape (cells, genes)
        Raw counts and denoised matrix.
    shrink : float ∈ [0, 1]
        0 → leave untouched, 1 → enforce exact column‑sum matching.
    max_factor : float
        Upper bound on any scaling factor (prevents explosion).

    Returns
    -------
    np.ndarray
        Scaled version of ``imputed``.
    """
    orig_sum = original.sum(axis=0)          # (genes,)
    imp_sum = imputed.sum(axis=0)            # (genes,)

    # Avoid division by zero – if a column vanished set factor = 1
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    # Linear interpolation between 1 (no scaling) and the full factor
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _low_rank_smoothing(
    X: np.ndarray,
    n_components: int,
    random_state: int | np.random.RandomState | None = None,
) -> np.ndarray:
    """Remove high‑frequency noise by Truncated‑SVD reconstruction.

    Parameters
    ----------
    X : np.ndarray, shape (cells, genes)
        Non‑negative matrix to be smoothed.
    n_components : int
        Number of singular vectors retained.
    random_state : int, RandomState or None
        For reproducibility of the randomized SVD.

    Returns
    -------
    np.ndarray
        Denoised matrix (still non‑negative).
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
    knn: int = 30,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    blend: float = 0.05,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_max_factor: float = 5.0,
    low_rank: bool = True,
    low_rank_components: int = 30,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved
    variance‑stabilising MAGIC pipeline.

    The function returns a dense ``np.ndarray`` of the same shape as ``X``
    (still in count‑space).  All heavy computations respect the 2‑CPU
    budget and the ~400 s time limit.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI (or read) counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph‑construction and diffusion hyper‑parameters (see
        ``graphtools.Graph``).  The defaults correspond to a slightly
        stronger diffusion than the original MAGIC (``t = 3``).

    blend : float ∈ [0, 1], default 0.05
        Fraction of the original raw counts mixed back into the final
        result (helps preserve genuine zeros).

    min_nonzero : float, default 0.5
        Values below this threshold are set to zero after the library‑size
        back‑scaling step (crucial for a low Poisson loss).

    gene_scale : bool, default True
        Whether to apply gene‑wise variance scaling before the diffusion.

    gene_scale_max_factor : float, default 5.0
        Upper bound for the gene‑wise scaling factor (prevents runaway
        amplification of ultra‑stable genes).

    low_rank : bool, default True
        Whether to apply a lightweight low‑rank (Truncated‑SVD) smoothing
        after the diffusion step.

    low_rank_components : int, default 30
        Number of singular vectors kept in the low‑rank projection.

    verbose : bool, default False
        Print a short diagnostic line when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ---------------------------------------------------------
    # 1️⃣  Input handling
    # ---------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # dense (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against pathological knn values
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # Preserve the raw matrix for later blending & scaling
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                     # per‑cell totals

    # ---------------------------------------------------------
    # 2️⃣  Freeman‑Tukey variance‑stabilising transform + cell‑norm
    # ---------------------------------------------------------
    X_ft = _ft_transform(X_raw)                         # √c + √(c+1)

    # Normalise each cell to unit sum – defines a “library size” for the FT data
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_ft, rescale=1.0, return_library_size=True
    )                                                    # shape (cells, genes)

    # ---------------------------------------------------------
    # 3️⃣  Gene‑wise variance scaling (optional)
    # ---------------------------------------------------------
    if gene_scale:
        gene_std = np.std(X_norm, axis=0, ddof=1)        # (genes,)
        eps = 1e-12
        # Inverse‑std scaling – large variance → down‑weight; small variance → up‑weight
        gene_factors = 1.0 / (gene_std + eps)
        # Clip to avoid extremely large factors for near‑zero‑variance genes
        gene_factors = np.clip(gene_factors, 0, 5.0)     # tighter than previous 10.0
        X_scaled = X_norm * gene_factors
    else:
        gene_factors = np.ones(n_genes, dtype=X_norm.dtype)
        X_scaled = X_norm

    # ---------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
    # ---------------------------------------------------------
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

    # Choose the data representation according to the solver type
    if solver == "approximate":
        # Nyström low‑rank approximation; ``data_nu`` lives in the
        # low‑dimensional “Nyström” space.
        data = graph.data_nu
    else:
        # Exact dense (or sparse) representation
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ---------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # ---------------------------------------------------------
    diff_op = graph.diff_op          # sparse transition matrix (cells × cells)
    imputed = scprep.utils.toarray(data)

    for _ in range(t):
        imputed = diff_op.dot(imputed)

    # Map back from the Nyström space to the original gene space if needed
    if solver == "approximate":
        imputed = graph.inverse_transform(imputed, columns=None)

    # ---------------------------------------------------------
    # 6️⃣  Undo gene‑wise variance scaling
    # ---------------------------------------------------------
    X_imputed_scaled = imputed / gene_factors   # broadcasting (cells, genes)

    # ---------------------------------------------------------
    # 7️⃣  Inverse FT (back to count‑like space)
    # ---------------------------------------------------------
    X_imputed = _ft_inverse(X_imputed_scaled)

    # ---------------------------------------------------------
    # 8️⃣  Optional low‑rank smoothing
    # ---------------------------------------------------------
    if low_rank and low_rank_components > 0:
        max_rank = min(n_cells, n_genes) - 1
        n_comp = int(min(low_rank_components, max_rank))
        X_imputed = _low_rank_smoothing(
            X_imputed, n_components=n_comp, random_state=random_state
        )

    # ---------------------------------------------------------
    # 9️⃣  Re‑scale each cell to its original raw library size
    # ---------------------------------------------------------
    eps = np.finfo(X_imputed.dtype).eps
    cell_sums = X_imputed.sum(axis=1) + eps          # (cells,)
    scale_factors = raw_libsize / cell_sums          # (cells,)
    X_imputed = X_imputed * scale_factors[:, None]   # broadcast

    # ---------------------------------------------------------
    # 🔟  Full gene‑wise shrinkage (align column sums exactly)
    # ---------------------------------------------------------
    if gene_scale:
        # Full correction (shrink=1.0) but keep a generous cap on the factor.
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=1.0,
            max_factor=gene_scale_max_factor,
        )

    # ---------------------------------------------------------
    # 1️⃣1️⃣  Blend a small fraction of raw counts (helps preserve true zeros)
    # ---------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ---------------------------------------------------------
    # 1️⃣2️⃣  Hard threshold – forces sub‑single‑molecule entries to zero
    # ---------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Final safety – clip any tiny negative artefacts that might have crept in
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        mse_dummy = "—"
        total = X_imputed.sum()
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={total:.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
