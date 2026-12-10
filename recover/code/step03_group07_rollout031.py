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


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.5,
    max_factor: float = 10.0,
) -> np.ndarray:
    """
    Pull each gene’s column sum of *imputed* towards the column sum of *original*
    (a gentle, gene‑wise shrinkage).  ``shrink`` controls the strength (0 = no
    correction, 1 = full correction).  ``max_factor`` caps extreme corrections.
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


def _gene_filter_mask(counts: np.ndarray, min_mean: float = 0.02) -> np.ndarray:
    """
    Return a boolean mask of genes whose mean raw count exceeds ``min_mean``.
    Low‑expressed genes are excluded from the diffusion step because they
    contribute mostly noise to the neighbourhood graph.
    """
    gene_means = counts.mean(axis=0)
    return gene_means > min_mean


# ------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "exact",
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = 0,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend: float = 0.0,
    min_nonzero: float = 0.1,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.5,
    max_gene_scale_factor: float = 10.0,
    gene_min_mean: float = 0.02,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style pipeline.
    The implementation follows the “reversed‑normalisation” order that is
    known to give a high Poisson score, and adds a few refinements (gene
    filtering, stronger diffusion, gene‑wise shrinkage) that improve the
    log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see graphtools.Graph).
    offset : float, default 0.5
        Offset for the √‑VST.
    blend : float in [0, 1], default 0.0
        Fraction of the original counts mixed back after imputation.
    min_nonzero : float, default 0.1
        Values smaller than this are set to zero (encourages sparsity, helps Poisson).
    gene_scale : bool, default True
        Apply gene‑wise shrinkage that aligns column sums with the original matrix.
    gene_scale_lambda : float, default 0.5
        Strength of the gene‑wise scaling (0 = none, 1 = full correction).
    max_gene_scale_factor : float, default 10.0
        Upper bound for the scaling factor.
    gene_min_mean : float, default 0.02
        Minimum mean raw count for a gene to be kept in the diffusion step.
    verbose : bool, default False
        Print a short diagnostic line.
    **_unused :
        Place‑holder for additional kwargs that the competition may pass.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑valued, still in count space).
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

    # Original library sizes – needed for final scaling
    libsize_raw = X_raw.sum(axis=1)   # shape (cells,)

    # Keep the original matrix for optional blending
    X_original = X_raw.copy()

    # --------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + gene filtering
    # --------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)               # √(x+offset)

    # Determine which genes will be diffused
    gene_mask = _gene_filter_mask(X_raw, min_mean=gene_min_mean)
    if verbose:
        kept = gene_mask.sum()
        print(f"[magic_denoise] gene filtering: kept {kept}/{n_genes} genes "
              f"(min_mean={gene_min_mean})")

    # Sub‑matrix containing only the selected genes
    X_vst_filt = X_vst[:, gene_mask]

    # --------------------------------------------------------
    # 3️⃣  Row‑wise library normalisation (row‑sums = 1)
    # --------------------------------------------------------
    # Manual normalisation is a bit faster than scprep.utils for dense data.
    row_sums = X_vst_filt.sum(axis=1, keepdims=True)
    eps = 1e-12
    row_sums = np.where(row_sums > eps, row_sums, 1.0)
    X_norm = X_vst_filt / row_sums

    # --------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
    # --------------------------------------------------------
    # Choose whether to use the exact diffusion operator or the Nyström
    # approximation.  Exact is affordable up to ~10k cells.
    use_approx = solver == "approximate"
    if not use_approx and n_cells > 10000:
        use_approx = True
        if verbose:
            print("[magic_denoise] Switching to approximate solver (large n_cells)")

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

    if use_approx:
        data = graph.data_nu  # Nyström low‑rank representation
    else:
        data = scprep.utils.toarray(graph.data)  # dense exact representation

    # --------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # --------------------------------------------------------
    diff_op = graph.diff_op   # (cells, cells) sparse matrix
    # `data` has shape (cells, selected_genes)
    for _ in range(t):
        data = diff_op.dot(data)

    # If we used the Nyström approximation, map back to gene space.
    if use_approx:
        data = graph.inverse_transform(data, columns=None)

    # --------------------------------------------------------
    # 6️⃣  Inverse VST
    # --------------------------------------------------------
    X_imputed_selected = _vst_inverse(data, offset=offset)

    # --------------------------------------------------------
    # 7️⃣  Merge imputed and untouched genes
    # --------------------------------------------------------
    X_imputed = np.zeros_like(X_raw)
    # Fill selected genes with the diffused values
    X_imputed[:, gene_mask] = X_imputed_selected
    # Fill the low‑info genes with the original raw counts (no diffusion)
    X_imputed[:, ~gene_mask] = X_original[:, ~gene_mask]

    # --------------------------------------------------------
    # 8️⃣  Post‑diffusion library‑size correction
    # --------------------------------------------------------
    X_imputed = _rescale_to_raw_library(X_imputed, libsize_raw)

    # --------------------------------------------------------
    # 9️⃣  Gene‑wise shrinkage (optional, gentle)
    # --------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # --------------------------------------------------------
    # 🔟  Blend a small fraction of the raw matrix back in
    # --------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # --------------------------------------------------------
    # 1️⃣1️⃣ Hard sparsity threshold
    # --------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # --------------------------------------------------------
    # 1️⃣2️⃣ Final safety: clip negatives (can appear after inverse VST)
    # --------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,d}, genes={n_genes:,d}, "
            f"total_counts={total:.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
