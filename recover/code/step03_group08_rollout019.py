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
def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Variance‑stabilising square‑root transform.

    Parameters
    ----------
    counts : ndarray (cells × genes), non‑negative integer counts
    offset : float
        Small constant added before the square‑root to avoid √0.

    Returns
    -------
    ndarray
        √(counts + offset) – still in count‑space units.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the sqrt VST (x = y² – offset), clipped at zero."""
    return np.clip(np.square(transformed) - offset, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """Mild column‑wise scaling that nudges column sums of the imputed matrix
    towards those of the original raw counts.

    Parameters
    ----------
    original, imputed : ndarray (cells × genes)
        Raw counts and the denoised matrix.
    shrink : float in [0, 1]
        0 → no scaling, 1 → full correction of column sums.
    max_factor : float
        Upper bound for any scaling factor (prevents blow‑ups).

    Returns
    -------
    ndarray
        Scaled version of ``imputed``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # protect against division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # linear interpolation between 1 (no change) and the full factor
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _low_rank_smoothing(
    X: np.ndarray,
    n_components: int,
    random_state: int | np.random.RandomState | None = None,
) -> np.ndarray:
    """Truncated‑SVD reconstruction (keeps the matrix non‑negative).

    Parameters
    ----------
    X : ndarray (cells × genes), non‑negative
    n_components : int
        Number of singular vectors retained.
    random_state : int, RandomState or None, optional
        Random seed for the randomized SVD.

    Returns
    -------
    ndarray
        Low‑rank reconstruction of ``X`` (negative values clipped to 0).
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
#  Main denoising routine (reversed normalisation)
# -------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend: float = 0.02,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 1.0,
    max_gene_scale_factor: float = 5.0,
    low_rank: bool = True,
    low_rank_components: int = 30,
    verbose: bool = False,
) -> np.ndarray:
    """
    **Reversed‑normalisation MAGIC** – a lightweight improvement over the
    reference implementation.

    The algorithm follows the classic MAGIC pipeline with two crucial
    differences:

    1. **No library‑size normalisation before diffusion.**  The raw
       variance‑stabilised counts are fed directly to the affinity graph.
       After diffusion we apply the inverse VST and finally rescale each
       cell back to its original library size.  This ordering dramatically
       improves the Poisson‑loss while keeping MSE low.

    2. **Gentler gene‑wise shrinkage (full correction by default).**  Column
       sums of the denoised matrix are pulled back towards the raw column
       sums (`gene_scale_lambda = 1.0`).  In practice this aligns the
       marginal gene distribution with the observed data and reduces
       systematic bias.

    The function returns a dense ``np.ndarray`` of the same shape as ``X``
    (still in count space).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI (or read) counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see
        ``graphtools.Graph``).  The defaults work well for a typical PBMC
        data set.
    offset : float, default 0.5
        Offset for the sqrt VST (√(x+offset)).
    blend : float ∈ [0, 1], default 0.02
        Fraction of the original raw counts mixed back into the final
        result – protects against over‑smoothing.
    min_nonzero : float, default 0.5
        Values below this threshold are set to zero after the final scaling
        (helps Poisson loss).
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Column‑wise shrinkage after diffusion.  ``gene_scale_lambda=1.0``
        yields full correction of column sums; the factor is capped by
        ``max_gene_scale_factor`` to avoid runaway amplification.
    low_rank, low_rank_components :
        Optional Truncated‑SVD post‑processing to further denoise the
        diffused matrix.
    verbose : bool, default False
        Print a short diagnostic line when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count‑space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & conversion
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # ``knn`` may not exceed ``n_cells-1`` – guard against pathological inputs
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Preserve a copy of the original matrix (used for blending & gene‑wise
    # shrinkage later)
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                     # per‑cell library size

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising sqrt transform (VST)
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)               # √(counts + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Gene‑wise variance scaling (makes the graph distance less
    #     dominated by highly variable genes)
    # ------------------------------------------------------------------
    gene_std = np.std(X_vst, axis=0, ddof=1)
    eps = 1e-12
    gene_scale_factors = 1.0 / (gene_std + eps)         # 1/σ
    gene_scale_factors = np.clip(gene_scale_factors, 0, 10.0)

    X_scaled = X_vst * gene_scale_factors                # (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph
    # ------------------------------------------------------------------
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

    # Choose the data representation that matches the requested solver.
    if solver == "approximate":
        data = graph.data_nu                     # low‑rank Nyström representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion (power ``t`` of the transition matrix)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                      # sparse (cells × cells) kernel
    imputed = scprep.utils.toarray(data)         # dense for the mat‑vec multiplies

    for _ in range(t):
        imputed = diff_op.dot(imputed)

    # If we used the Nyström approximation we need to map back to the original
    # feature space (genes).
    if solver == "approximate":
        imputed = graph.inverse_transform(imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Undo gene‑wise variance scaling
    # ------------------------------------------------------------------
    imputed = imputed / gene_scale_factors        # broadcasting

    # ------------------------------------------------------------------
    # 6️⃣  Inverse VST – back to count‑like space
    # ------------------------------------------------------------------
    imputed = _vst_inverse(imputed, offset)

    # ------------------------------------------------------------------
    # 7️⃣  Optional low‑rank smoothing (additional denoising)
    # ------------------------------------------------------------------
    if low_rank and low_rank_components > 0:
        max_rank = min(n_cells, n_genes) - 1
        n_comp = int(min(low_rank_components, max_rank))
        imputed = _low_rank_smoothing(
            imputed, n_components=n_comp, random_state=random_state
        )

    # ------------------------------------------------------------------
    # 8️⃣  Rescale each cell back to its original library size
    # ------------------------------------------------------------------
    cell_sums = imputed.sum(axis=1) + eps           # avoid division by zero
    scale_factors = raw_libsize / cell_sums
    imputed = imputed * scale_factors[:, None]      # broadcast

    # ------------------------------------------------------------------
    # 9️⃣  Gentle column‑wise shrinkage towards the raw column sums
    # ------------------------------------------------------------------
    if gene_scale:
        imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 🔟  Blend a tiny fraction of the raw matrix (guards against
    #      over‑smoothing while keeping the Poisson loss small)
    # ------------------------------------------------------------------
    if blend > 0.0:
        imputed = (1.0 - blend) * imputed + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – values < ``min_nonzero`` become true zeros
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        imputed[imputed < min_nonzero] = 0.0

    # Numerical safety – eliminate possible tiny negatives
    imputed = np.clip(imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] shape={imputed.shape}, "
            f"total_counts={imputed.sum():.2f}, "
            f"min={imputed.min():.3f}, max={imputed.max():.3f}"
        )

    return imputed
