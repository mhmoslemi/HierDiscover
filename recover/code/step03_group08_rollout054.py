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
def _anscombe_transform(counts: np.ndarray,
                        offset: float = 3.0 / 8.0,
                        scale: float = 2.0) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform:
        y = scale * sqrt(counts + offset)
    The default parameters correspond to the classic Anscombe transform
    (scale = 2, offset = 3/8).
    """
    return scale * np.sqrt(counts + offset)


def _anscombe_inverse(transformed: np.ndarray,
                      offset: float = 3.0 / 8.0,
                      scale: float = 2.0) -> np.ndarray:
    """
    Inverse of the Anscombe transform:
        x = ( (y / scale) ** 2 ) - offset
    Values are clipped to zero to keep the matrix non‑negative.
    """
    return np.clip((transformed / scale) ** 2 - offset, 0, None)


def _gene_shrink_scaling(original: np.ndarray,
                         imputed: np.ndarray,
                         shrink: float,
                         max_factor: float) -> np.ndarray:
    """
    Gentle gene‑wise scaling that drives column sums of ``imputed``
    towards those of ``original``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _low_rank_smoothing(X: np.ndarray,
                        n_components: int,
                        random_state: int | np.random.RandomState | None = None) -> np.ndarray:
    """
    Truncated‑SVD low‑rank reconstruction.  The result is forced to be
    non‑negative (small negatives are clipped to zero).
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
    knn: int = 40,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # VST parameters (Anscombe)
    offset: float = 3.0 / 8.0,
    scale: float = 2.0,
    # Post‑processing
    blend: float = 0.0,
    min_nonzero: float = 0.5,
    gene_scale: bool = False,
    gene_scale_lambda: float = 0.0,
    max_gene_scale_factor: float = 3.0,
    low_rank: bool = True,
    low_rank_components: int = 30,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑style
    pipeline with the following key ideas:

    1. **Anscombe VST** (sqrt‐transform with offset = 3/8 and scaling = 2)
       – variance stabilises Poisson counts.
    2. **No per‑cell normalisation before diffusion** – the diffusion
       operates on the raw VST matrix (reversed normalisation order).
    3. **Mild gene‑wise variance weighting** before graph construction.
    4. **Diffusion** (t steps) on the graph.
    5. **Undo gene weighting**, inverse VST and (optionally) low‑rank
       smoothing.
    6. **Rescale each cell to its original library size**, optional
       gene‑wise shrinkage, tiny raw‑count blending and a hard zero‑threshold.

    The function returns a dense ``np.ndarray`` of the same shape as ``X``,
    still in count‑space (non‑negative).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input handling & sanity checks
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # sanity‑check knn
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # keep a copy of the raw matrix for optional blending / gene‑scale step
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                     # per‑cell library sizes

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe) – still in count‑space
    # ------------------------------------------------------------------
    X_vst = _anscombe_transform(X_raw, offset=offset, scale=scale)   # (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Gene‑wise variance weighting (helps the diffusion geometry)
    # ------------------------------------------------------------------
    gene_std = np.std(X_vst, axis=0, ddof=1)
    eps = 1e-12
    gene_factors = 1.0 / (gene_std + eps)
    gene_factors = np.clip(gene_factors, 0, 10.0)          # limit extreme weights
    X_weighted = X_vst * gene_factors                     # (cells, genes)

    # ------------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_weighted,
        n_pca=n_pca if X_weighted.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose the representation that matches the requested solver
    if solver == "approximate":
        data = graph.data_nu                     # Nyström / low‑rank embedding
    else:
        data = scprep.utils.toarray(graph.data)   # exact dense representation

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                # row‑stochastic transition matrix
    imputed = data
    for _ in range(t):
        imputed = diff_op.dot(imputed)

    # If we used the Nyström approximation we must map back to the original
    # feature space (genes).
    if solver == "approximate":
        imputed = graph.inverse_transform(imputed, columns=None)

    # ------------------------------------------------------------------
    # 6️⃣  Undo gene‑wise weighting
    # ------------------------------------------------------------------
    imputed_unscaled = imputed / gene_factors    # broadcasting over columns

    # ------------------------------------------------------------------
    # 7️⃣  Inverse Anscombe transform – back to a count‑like scale
    # ------------------------------------------------------------------
    X_imputed = _anscombe_inverse(imputed_unscaled,
                                   offset=offset,
                                   scale=scale)

    # ------------------------------------------------------------------
    # 8️⃣  Optional low‑rank smoothing (helps MSE)
    # ------------------------------------------------------------------
    if low_rank and low_rank_components > 0:
        max_rank = min(n_cells, n_genes) - 1
        n_comp = int(min(low_rank_components, max_rank))
        X_imputed = _low_rank_smoothing(
            X_imputed,
            n_components=n_comp,
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # 9️⃣  Rescale each cell to its original library size
    # ------------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1) + eps        # avoid division by zero
    scale_factors = raw_libsize / cell_sums        # (cells,)
    X_imputed = X_imputed * scale_factors[:, None]  # broadcast

    # ------------------------------------------------------------------
    # 🔟  Gentle gene‑wise shrinkage (optional, defaults off)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Blend a tiny fraction of the raw matrix (guards against
    #       over‑smoothing) – default is 0 (no blending)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Hard threshold – forces sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – eliminate possible tiny negatives
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
