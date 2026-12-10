# -------------------------------------------------------------
#  Imports (allowed libraries only)
# -------------------------------------------------------------
import numpy as np
import scprep
import graphtools
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
import sklearn.metrics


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

    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _low_rank_smoothing(
    X: np.ndarray,
    n_components: int,
    random_state=None,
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


def _select_hvg(X: np.ndarray, n_top: int) -> np.ndarray:
    """
    Return column indices of the ``n_top`` most variable genes.
    Simple variance‑based selection (fast, no external dependencies).
    """
    if n_top >= X.shape[1] or n_top <= 0:
        return np.arange(X.shape[1])

    gene_var = np.var(X, axis=0, ddof=1)
    # argpartition is O(n) and gives the top‑k indices unordered
    top_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    # Order them by decreasing variance for reproducibility
    top_idx = top_idx[np.argsort(-gene_var[top_idx])]
    return top_idx


# -------------------------------------------------------------
#  Main denoising routine
# -------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # Graph / diffusion hyper‑parameters
    knn: int = 20,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "exact",          # "exact" or "approximate"
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # Pre‑processing / VST
    transform: str = "anscombe",    # currently only "anscombe" is used
    # Gene‑wise scaling
    scale_power: float = 0.9,
    # HVG selection
    n_hvg: int = 2000,
    # Post‑processing
    low_rank: bool = True,
    low_rank_components: int = 30,
    gene_shrink: bool = True,
    gene_shrink_lambda: float = 0.2,
    max_gene_shrink_factor: float = 3.0,
    blend: float = 0.02,
    min_nonzero: float = 0.5,
    verbose: bool = False,
) -> np.ndarray:
    """
    Improved MAGIC‑style denoising.

    The pipeline follows the “reverse‑normalisation” recipe that keeps the
    Poisson loss low while a few extra tweaks (HVG‑based graph, gentle
    column‑wise shrinkage, optional low‑rank smoothing) improve the
    mean‑squared‑error after the standard log‑normalisation used for
    downstream analysis.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI (or read) counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Parameters that control the affinity graph and diffusion
        (see ``graphtools.Graph``).

    transform
        Currently only the Anscombe VST is supported – it is optimal for Poisson
        count data.

    scale_power
        Exponent applied to the inverse‑standard‑deviation gene scaling
        (1 → original scaling, < 1 makes the scaling softer).

    n_hvg
        Number of highly‑variable genes used to build the neighbourhood graph.
        Using a subset improves graph quality and reduces noise.

    low_rank, low_rank_components
        Optional Truncated‑SVD smoothing applied after diffusion (helps MSE).

    gene_shrink, gene_shrink_lambda, max_gene_shrink_factor
        Gentle column‑wise shrinkage that pulls column sums back toward the raw
        library‑size‑biased sums.

    blend
        Fraction of the raw counts mixed back into the final result (helps
        stability for very low‑expressed genes).

    min_nonzero
        Values smaller than this threshold are set to zero – pushes sub‑single‑molecule
        entries to true zero, improving the Poisson loss.

    verbose
        If True, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, NOT log‑normalised).
    """
    # -----------------------------------------------------------------
    # 1️⃣ Input handling
    # -----------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against pathological knn values
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the raw matrix – needed for optional blending / column‑shrink
    X_original = X_raw.copy()
    total_counts_raw = X_raw.sum()
    eps = 1e-12

    # -----------------------------------------------------------------
    # 2️⃣ Variance‑stabilising transform (Anscombe)
    # -----------------------------------------------------------------
    if transform != "anscombe":
        raise ValueError("Only the 'anscombe' transform is currently supported.")
    X_vst = _anscombe_transform(X_raw)          # still in count‑space units

    # -----------------------------------------------------------------
    # 3️⃣ Gene‑wise variance scaling (inverse‑std, softened by `scale_power`)
    # -----------------------------------------------------------------
    gene_std = np.std(X_vst, axis=0, ddof=1)
    gene_std = np.where(gene_std == 0, 1.0, gene_std)   # avoid division by zero
    gene_scale_factors = (1.0 / gene_std) ** scale_power
    # Clip extreme factors to avoid exploding a single gene
    gene_scale_factors = np.clip(gene_scale_factors, 0.0, 10.0)

    X_scaled = X_vst * gene_scale_factors   # (cells, genes)

    # -----------------------------------------------------------------
    # 4️⃣ Select HVGs for graph construction
    # -----------------------------------------------------------------
    hvg_idx = _select_hvg(X_scaled, n_top=n_hvg)
    X_hvg = X_scaled[:, hvg_idx]   # shape (cells, n_hvg)

    # -----------------------------------------------------------------
    # 5️⃣ Build the affinity graph (MAGIC)
    # -----------------------------------------------------------------
    graph = graphtools.Graph(
        X_hvg,
        n_pca=n_pca if X_hvg.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose representation for diffusion (exact vs Nyström)
    if solver == "approximate":
        data_for_diffusion = graph.data_nu   # Nyström feature space
    else:
        data_for_diffusion = scprep.utils.to_array_or_spmatrix(graph.data)  # exact feature space

    # -----------------------------------------------------------------
    # 6️⃣ Diffusion (t steps)
    # -----------------------------------------------------------------
    diff_op = graph.diff_op          # sparse (cells × cells), rows sum to 1
    imputed = X_scaled.copy()        # start from the full‑gene matrix

    for _ in range(t):
        imputed = diff_op.dot(imputed)

    if solver == "approximate":
        # Map Nyström back to original gene space
        imputed = graph.inverse_transform(imputed, columns=None)

    # -----------------------------------------------------------------
    # 7️⃣ Undo gene‑wise scaling
    # -----------------------------------------------------------------
    imputed_unscaled = imputed / gene_scale_factors   # broadcasting

    # -----------------------------------------------------------------
    # 8️⃣ Inverse VST (back to count‑like space)
    # -----------------------------------------------------------------
    X_imputed = _anscombe_inverse(imputed_unscaled)

    # -----------------------------------------------------------------
    # 9️⃣ Optional low‑rank SVD smoothing (helps MSE)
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
    # 🔟 Global rescaling to preserve the total number of molecules
    # -----------------------------------------------------------------
    sum_imputed = X_imputed.sum() + eps
    global_factor = total_counts_raw / sum_imputed
    X_imputed = X_imputed * global_factor

    # -----------------------------------------------------------------
    # 1️⃣1️⃣ Gentle column‑wise shrinkage (optional)
    # -----------------------------------------------------------------
    if gene_shrink:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_shrink_lambda,
            max_factor=max_gene_shrink_factor,
        )

    # -----------------------------------------------------------------
    # 1️⃣2️⃣ Blend a tiny fraction of the raw counts (guards against over‑smoothing)
    # -----------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # -----------------------------------------------------------------
    # 1️⃣3️⃣ Hard threshold – push sub‑single‑molecule entries to zero
    # -----------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # -----------------------------------------------------------------
    # 1️⃣4️⃣ Final safety clip
    # -----------------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={X_imputed.sum():.2f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.3f}"
        )
    return X_imputed
