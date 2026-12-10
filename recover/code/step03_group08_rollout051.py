# -------------------------------------------------------------
#  Imports (allowed libraries only)
# -------------------------------------------------------------
import numpy as np
import scprep
import graphtools
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
import scanpy as sc  # only for side‑effects (graph utilities)

# -------------------------------------------------------------
#  Helper functions – keep them at module level
# -------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Variance‑stabilising square‑root transform."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the square‑root VST (x = y² – offset).  Clip at zero."""
    return np.clip(np.square(transformed) - offset, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that pushes column sums of ``imputed`` towards
    those of ``original``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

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
    """Truncated‑SVD reconstruction (still non‑negative)."""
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
def magic_denoise(X, **kwargs):
    """
    Improved MAGIC‑style denoising for raw UMI count matrices.

    Parameters are passed via ``kwargs``; any omitted argument takes the
    value shown in the defaults below.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space).
    """
    # -------------------------- 1️⃣ defaults & kwargs -------------------------
    knn = kwargs.get("knn", 20)
    t = kwargs.get("t", 1)
    n_pca = kwargs.get("n_pca", 50)
    solver = kwargs.get("solver", "approximate")
    decay = kwargs.get("decay", 0.5)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 2)
    offset = kwargs.get("offset", 0.5)
    blend = kwargs.get("blend", 0.01)
    min_nonzero = kwargs.get("min_nonzero", 0.3)
    gene_scale = kwargs.get("gene_scale", True)
    gene_scale_lambda = kwargs.get("gene_scale_lambda", 0.5)
    max_gene_scale_factor = kwargs.get("max_gene_scale_factor", 3.0)
    low_rank = kwargs.get("low_rank", True)
    low_rank_components = kwargs.get("low_rank_components", 40)
    verbose = kwargs.get("verbose", False)
    # ``budget_s`` is accepted for compatibility but not used directly.
    _ = kwargs.get("budget_s", None)

    # -------------------------- 2️⃣ input handling -------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)      # dense, float64
    n_cells, n_genes = X_raw.shape
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                         # original library sizes

    # -------------------------- 3️⃣ VST + per‑cell normalisation ----------
    X_vst = _vst_transform(X_raw, offset)                   # √(counts+offset)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                        # rows sum to 1

    # -------------------------- 4️⃣ Gene‑wise variance weighting ----------
    if gene_scale:
        gene_std = np.std(X_norm, axis=0, ddof=1)
        eps = 1e-12
        # Clip extreme weights – 5 is a safe upper bound
        gene_scale_factors = np.clip(1.0 / (gene_std + eps), 0, 5.0)
        X_scaled = X_norm * gene_scale_factors
    else:
        gene_scale_factors = np.ones(n_genes, dtype=np.float64)
        X_scaled = X_norm

    # -------------------------- 5️⃣ Build affinity graph -----------------
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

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

    # Choose the data matrix that will be diffused
    if solver == "approximate":
        data = graph.data_nu                     # low‑rank Nyström representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # -------------------------- 6️⃣ Diffusion -----------------------------
    diff_op = graph.diff_op                                 # sparse (cells×cells)
    imputed = scprep.utils.toarray(data)                    # dense (cells×features)

    for _ in range(t):
        imputed = diff_op.dot(imputed)

    # One extra diffusion step and a weighted blend (70 % t‑step, 30 % (t+1)‑step)
    extra = diff_op.dot(imputed)
    weight_t = 0.7
    imputed = weight_t * imputed + (1.0 - weight_t) * extra

    # Map back to gene space if we used the Nyström approximation
    if solver == "approximate":
        imputed = graph.inverse_transform(imputed, columns=None)

    # -------------------------- 7️⃣ Undo gene variance weighting ---------
    imputed = imputed / gene_scale_factors   # broadcasting over columns

    # -------------------------- 8️⃣ Inverse VST ---------------------------
    X_imputed = _vst_inverse(imputed, offset)

    # -------------------------- 9️⃣ Low‑rank SVD smoothing ---------------
    if low_rank and low_rank_components > 0:
        max_rank = min(n_cells, n_genes) - 1
        n_comp = int(min(low_rank_components, max_rank))
        X_imputed = _low_rank_smoothing(
            X_imputed,
            n_components=n_comp,
            random_state=random_state,
        )

    # -------------------------- 🔟 Rescale to original library -------
    eps = 1e-12
    cell_sums = X_imputed.sum(axis=1) + eps
    scale_factors = raw_libsize / cell_sums
    X_imputed = X_imputed * scale_factors[:, None]

    # -------------------------- 1️⃣1️⃣ Gentle column‑sum shrinkage -------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # -------------------------- 1️⃣2️⃣ Blend a sliver of raw counts -------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # -------------------------- 1️⃣3️⃣ Hard threshold --------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Final safety clip (no negative entries)
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total={X_imputed.sum():.2f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.3f}"
        )

    return X_imputed
