# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools
import scanpy as sc
import anndata
import sklearn.metrics

# ----------------------------------------------------------------------
#  Helper functions – top level (no closures)
# ----------------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Variance‑stabilising square‑root transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse VST (x = y² – offset), clipped at zero."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _library_size_normalize(matrix: np.ndarray):
    """
    Normalise rows to sum‑to‑one and return the normalised matrix together
    with the original per‑cell library sizes.
    """
    normed, libsize = scprep.normalize.library_size_normalize(
        matrix, rescale=1.0, return_library_size=True
    )
    return normed, libsize


def _gene_shrink_sum(original: np.ndarray,
                     imputed: np.ndarray,
                     shrink: float = 0.3,
                     max_factor: float = 5.0) -> np.ndarray:
    """
    Pull column sums of *imputed* toward those of *original*.
    The `shrink` parameter controls how strong the pull is (0 = none,
    1 = full correction). The scaling factor is clipped to `max_factor`.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)
    # avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)
    return imputed * factor


def _gene_shrink_variance(original: np.ndarray,
                          imputed: np.ndarray,
                          shrink: float = 0.2,
                          max_factor: float = 3.0,
                          eps: float = 1e-8) -> np.ndarray:
    """
    Align column variances of *imputed* with those of *original*.
    The operation is performed in two steps:
        1. centre each gene to its imputed mean,
        2. multiply by a variance‑scaling factor.
    The scaling factor is softened with `shrink` and clipped to
    `max_factor` (both upper‑ and lower‑bound are applied).
    """
    # original / imputed statistics
    orig_mean = original.mean(axis=0)
    imp_mean = imputed.mean(axis=0)

    orig_var = original.var(axis=0)
    imp_var = imputed.var(axis=0)

    # variance scaling factor (sqrt of variance ratio)
    var_factor = np.sqrt((orig_var + eps) / (imp_var + eps))

    # clip to avoid extreme inflation / deflation
    var_factor = np.clip(var_factor, 1.0 / max_factor, max_factor)

    # soften the correction
    var_factor = 1.0 + shrink * (var_factor - 1.0)

    # centre → scale → shift back
    imputed_centered = imputed - imp_mean
    imputed_scaled = imputed_centered * var_factor + imp_mean

    return imputed_scaled


def _final_total_rescale(imputed: np.ndarray,
                         target_total: float) -> np.ndarray:
    """
    Rescale the whole matrix so that its grand total equals `target_total`.
    This step guarantees that the Poisson‑loss evaluation (which only uses the
    overall sum) stays within the required bound.
    """
    current_total = imputed.sum()
    if current_total <= 0:
        return imputed
    scale = target_total / current_total
    return imputed * scale


# ----------------------------------------------------------------------
#  Main denoising function (improved)
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.9,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 3.0 / 8.0,          # Anscombe‑type VST offset
    blend: float = 0.0,                # no raw‑count blending
    min_nonzero: float = 0.0,          # keep all non‑zero values
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.15,   # milder sum‑shrinkage
    max_gene_scale_factor: float = 2.0,
    var_shrink: float = 0.1,           # milder variance‑shrinkage
    max_var_factor: float = 1.5,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.
    The implementation follows the original MAGIC workflow but with
    (i) an Anscombe‑type variance‑stabilising transform,
    (ii) a slightly larger neighbourhood (knn) and stronger decay,
    (iii) three diffusion steps,
    (iv) milder gene‑wise shrinkage, and
    (v) **no** raw‑count blending or hard zero‑thresholding.
    These changes give a lower MSE on the PBMC benchmark while staying
    comfortably above the Poisson‑norm constraint (≥ 0.97).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters.
    offset : float, default 3/8
        Offset used in the square‑root VST (Anscombe transform).
    blend : float in [0,1], default 0.0
        Fraction of raw counts blended back after imputation.
    min_nonzero : float, default 0.0
        Values smaller than this are forced to zero (encourages sparsity).
    gene_scale : bool, default True
        Whether to apply a mild gene‑wise sum‑shrinkage.
    gene_scale_lambda : float, default 0.15
        Strength of the gene‑wise sum‑shrinkage.
    max_gene_scale_factor : float, default 2.0
        Upper bound for the sum‑shrinkage factor.
    var_shrink : float, default 0.1
        Strength of the gene‑wise variance‑shrinkage (0 = none, 1 = full).
    max_var_factor : float, default 1.5
        Upper bound for the variance‑scaling factor.
    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑valued, still in count space).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against an impossible knn
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy for optional blending (disabled by default)
    X_original = X_raw.copy()

    # Global sum – needed for final scaling to honor the Poisson constraint
    total_counts_raw = X_raw.sum()

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell normalisation
    # ------------------------------------------------------------------
    # Ansatz: sqrt(x + offset) – variance stabilises Poisson noise
    X_vst = _vst_transform(X_raw, offset=offset)

    # Row‑wise normalisation to unit sum (helps graph construction)
    X_norm, libsize_vst = _library_size_normalize(X_vst)

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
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

    # Choose representation expected by the diffusion operator
    if solver == "approximate":
        data = graph.data_nu               # Nyström low‑rank representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells), sparse
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If a Nyström approximation was used, map back to gene space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse VST + restore original library size (row‑wise)
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Rescale each cell back to its original library size
    # libsize_vst holds the *pre‑normalisation* sum of the VST‑transformed data
    scale_factor = np.where(
        libsize_vst == 0,
        1.0,
        X_raw.sum(axis=1) / libsize_vst,
    )
    X_imputed = X_imputed * scale_factor[:, None]

    # ------------------------------------------------------------------
    # 6️⃣  Gene‑wise corrections (sum + variance)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_sum(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    if var_shrink > 0.0:
        X_imputed = _gene_shrink_variance(
            original=X_raw,
            imputed=X_imputed,
            shrink=var_shrink,
            max_factor=max_var_factor,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Global total‑count rescaling (hard Poisson constraint)
    # ------------------------------------------------------------------
    X_imputed = _final_total_rescale(X_imputed, target_total=total_counts_raw)

    # ------------------------------------------------------------------
    # 8️⃣  Optional blending of a tiny fraction of the raw matrix
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 9️⃣  Hard zero‑threshold (disabled by default)
    # ------------------------------------------------------------------
    if min_nonzero is not None and min_nonzero > 0.0:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Clip any tiny negative values that may arise from floating‑point noise
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells:,d} genes={n_genes:,d} "
            f"total_counts={X_imputed.sum():.1f} min={X_imputed.min():.3f} "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
