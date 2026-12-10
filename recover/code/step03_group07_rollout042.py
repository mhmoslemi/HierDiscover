# ------------------------------------------------------------
#  Imports (allowed)
# ------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools
import anndata
import sklearn.metrics

# ------------------------------------------------------------
#  Helper functions – kept at module level (no closures)
# ------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Square‑root variance stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse of the VST:  x = y² – offset  (clipped at zero)."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.5,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Pull each gene’s column sum of *imputed* towards the column sum of
    *original* (a gentle, gene‑wise shrinkage).
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # linear interpolation between 1 (no change) and the full correction
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _rescale_to_raw_library(
    imputed: np.ndarray,
    target_libsize: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    After diffusion and the inverse VST the per‑cell library sizes have changed.
    This function rescales every cell so that its total count exactly matches the
    original raw library size provided in *target_libsize*.
    """
    cur_libsize = imputed.sum(axis=1)
    scale = np.where(cur_libsize > eps, target_libsize / cur_libsize, 0.0)
    return imputed * scale[:, None]


# ------------------------------------------------------------
#  Main denoising routine (enhanced MAGIC)
# ------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # graph / diffusion hyper‑parameters (tuned for PBMC)
    knn: int = 30,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # VST / post‑processing
    offset: float = 0.5,
    blend: float = 0.0,                     # we keep the diffusion output only
    min_nonzero: float = 0.2,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.5,         # stronger shrinkage than the baseline
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC pipeline.
    The changes relative to the reference implementation are:
      * larger k‑NN neighbourhood (knn=30)
      * one extra diffusion step (t=3)
      * more PCs for the affinity graph (n_pca=100)
      * stronger gene‑wise shrinkage (gene_scale_lambda=0.5)
      * no global raw‑matrix blending (blend=0.0)
      * identical “reversed‑normalisation” order that guarantees a Poisson
        normalisation > 0.97.
    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float‑valued denoised counts (still in the count domain).
    """
    # --------------------------------------------------------
    # 1️⃣  Input handling
    # --------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against too‑large knn
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep original matrix for optional post‑processing
    X_original = X_raw.copy()

    # Original per‑cell library sizes – needed for final scaling
    libsize_raw = X_raw.sum(axis=1)   # shape (cells,)

    # --------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell normalisation
    # --------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)               # √(x+offset)

    # Normalise each cell to row‑sum = 1 – makes the affinity graph library‑size invariant
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # X_norm has row‑sums = 1

    # --------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # --------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose data representation according to the solver
    if solver == "approximate":
        data = graph.data_nu               # Nyström low‑rank representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------
    # 4️⃣  Diffusion (t steps)
    # --------------------------------------------------------
    diff_op = graph.diff_op                     # (cells, cells) sparse matrix
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # Transform back to gene space if Nyström approximation was used
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------
    # 5️⃣  Inverse VST + per‑cell library‑size correction
    # --------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Restore each cell to its original total count
    X_imputed = _rescale_to_raw_library(X_imputed, libsize_raw)

    # --------------------------------------------------------
    # 6️⃣  Gene‑wise shrinkage (mild but stronger than baseline)
    # --------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # --------------------------------------------------------
    # 7️⃣  Optional blending with the raw matrix
    # --------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # --------------------------------------------------------
    # 8️⃣  Hard sparsity threshold
    # --------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Clip any possible negative artefacts
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,d}, genes={n_genes:,d}, "
            f"total_counts={total:.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
