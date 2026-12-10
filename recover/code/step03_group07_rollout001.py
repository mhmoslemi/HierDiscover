# ------------------------------------------------------------
#  Imports (all allowed in the competition)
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
    """Square‑root variance‑stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse of the VST:  x = y² – offset  (clipped at zero)."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.3,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Pull each gene’s column sum of *imputed* towards the column sum of *original*
    (a gentle, gene‑wise shrinkage).
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # protect from division by zero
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
#  Main denoising routine
# ------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 0.7,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend: float = 0.01,
    min_nonzero: float = 0.1,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.45,
    max_gene_scale_factor: float = 5.0,
    transform_blend: float = 0.07,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.
    The implementation follows the “reversed‑normalisation” order that
    yields a high Poisson score and adds a few tweaks (stronger gene‑wise
    shrinkage, extra blending in the transformed space, more diffusion steps)
    that usually improve the MSE on PBMC data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    offset : float, default 0.5
        Offset for the √‑VST.
    blend : float in [0, 1], default 0.01
        Fraction of the original counts mixed back after the whole pipeline.
    min_nonzero : float, default 0.1
        Values smaller than this are set to zero (encourages sparsity).
    gene_scale : bool, default True
        Apply a mild gene‑wise shrinkage that aligns column sums with the
        original matrix.
    gene_scale_lambda : float, default 0.45
        Strength of the gene‑wise scaling (0 = none, 1 = full correction).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the scaling factor applied per gene.
    transform_blend : float in [0, 1], default 0.07
        Blend between the diffused representation and the original
        (VST‑normalised) data *before* inverting the VST.
    verbose : bool, default False
        Print a short diagnostic line.
    **_unused :
        Placeholder for additional kwargs that the competition may pass.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑valued, still in raw‑count space).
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

    # Keep a copy of the original matrix for blending later
    X_original = X_raw.copy()

    # Original library sizes – needed for final scaling
    libsize_raw = X_raw.sum(axis=1)   # shape (cells,)

    # --------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell normalisation
    # --------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)               # √(x+offset)

    # Normalise each cell to sum = 1 – makes graph construction library‑size
    # invariant.
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # row‑sums = 1

    # --------------------------------------------------------
    # 3️⃣  Choose solver (exact for small matrices, approx otherwise)
    # --------------------------------------------------------
    solver = "exact" if n_cells <= 3000 else "approximate"

    # --------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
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

    # Choose the data on which diffusion will be performed
    if solver == "approximate":
        data = graph.data_nu               # Nyström low‑rank representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)   # full

    # --------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # --------------------------------------------------------
    diff_op = graph.diff_op                     # (cells, cells) sparse matrix
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If Nyström approximation was used we must transform back to the original
    # (VST‑normalised) gene space.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------
    # 6️⃣  Blend in the original (VST‑normalised) data before inverse VST
    # --------------------------------------------------------
    if transform_blend > 0.0:
        data_imputed = (1.0 - transform_blend) * data_imputed + transform_blend * X_norm

    # --------------------------------------------------------
    # 7️⃣  Inverse VST + per‑cell library‑size correction
    # --------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Rescale each cell to match the original raw library size.
    X_imputed = _rescale_to_raw_library(X_imputed, libsize_raw)

    # --------------------------------------------------------
    # 8️⃣  Gene‑wise shrinkage (optional, gentle)
    # --------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # --------------------------------------------------------
    # 9️⃣  Blend a small fraction of the raw matrix back in
    # --------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # --------------------------------------------------------
    # 🔟  Hard sparsity threshold
    # --------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Clip any tiny negative values that can appear due to floating‑point rounding
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,d}, genes={n_genes:,d}, "
            f"total_counts={total:.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
