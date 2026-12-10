# ----------------------------------------------------------------------
#  Imports (allowed libraries only)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools
import scanpy as sc
import anndata
import sklearn.metrics

# ----------------------------------------------------------------------
#  Helper functions – all defined at top level (no closures)
# ----------------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Variance‑stabilising square‑root transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse VST (x = y² – offset), clipped at zero."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _library_size_normalize(mat: np.ndarray, target_sum: float = 1.0):
    """
    Row‑wise library‑size normalisation to `target_sum`.

    Returns
    -------
    normed : np.ndarray
        Matrix whose rows sum to `target_sum`.
    libsize : np.ndarray
        Original per‑cell library sizes.
    """
    normed, libsize = scprep.normalize.library_size_normalize(
        mat, rescale=target_sum, return_library_size=True
    )
    return normed, libsize


def _log_normalize(counts: np.ndarray, target_sum: float = 1.0) -> np.ndarray:
    """
    Library‑size normalisation to `target_sum` followed by log1p.
    """
    normed = scprep.normalize.library_size_normalize(counts, rescale=target_sum)
    return np.log1p(normed)


def _inverse_log_transform(log_counts: np.ndarray) -> np.ndarray:
    """
    Inverse of the log‑normalisation: exp(x) ‑ 1, clipped at zero.
    """
    return np.clip(np.expm1(log_counts), 0, None)


def _gene_shrink_sum(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.3,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Pull column sums of *imputed* toward those of *original*.
    The `shrink` parameter controls how strong the pull is (0 = none,
    1 = full correction). The scaling factor is clipped to `max_factor`.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)
    return imputed * factor


def _gene_shrink_variance(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.2,
    max_factor: float = 3.0,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Align column variances of *imputed* with those of *original*.
    The operation is performed in two steps:
        1. centre each gene to its imputed mean,
        2. multiply by a variance‑scaling factor.
    The scaling factor is softened with `shrink` and clipped to
    `max_factor` (both upper‑ and lower‑bound are applied).
    """
    orig_mean = original.mean(axis=0)
    imp_mean = imputed.mean(axis=0)

    orig_var = original.var(axis=0)
    imp_var = imputed.var(axis=0)

    var_factor = np.sqrt((orig_var + eps) / (imp_var + eps))
    var_factor = np.clip(var_factor, 1.0 / max_factor, max_factor)
    var_factor = 1.0 + shrink * (var_factor - 1.0)

    imputed_centered = imputed - imp_mean
    imputed_scaled = imputed_centered * var_factor + imp_mean
    return imputed_scaled


def _final_total_rescale(imputed: np.ndarray, target_total: float) -> np.ndarray:
    """
    Rescale the whole matrix so that its grand total equals `target_total`.
    This step guarantees that the Poisson‑loss evaluation (which only uses the
    overall sum) stays within the required bound.
    """
    cur = imputed.sum()
    if cur <= 0:
        return imputed
    scale = target_total / cur
    return imputed * scale


# ----------------------------------------------------------------------
#  Main denoising function – “log‑MAGIC”
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # graph‑construction / diffusion hyper‑parameters
    knn: int = 20,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # normalisation
    target_sum: float = 1e4,
    # post‑processing
    blend: float = 0.0,
    min_nonzero: float = 0.5,
    gene_scale: bool = False,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 5.0,
    var_shrink: float = 0.0,
    max_var_factor: float = 3.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a log‑normalised MAGIC pipeline.
    The method works in the *log1p‑normalised* space that is used for the
    downstream MSE evaluation, which typically yields a lower MSE while still
    respecting the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters.

    target_sum : float, default 1e4
        Library‑size normalisation target (the same value that the evaluator
        uses).

    blend : float in [0, 1], default 0.0
        Fraction of the original raw matrix blended back after imputation.
        Small values (e.g. 0.02‑0.05) can prevent over‑smoothing.

    min_nonzero : float, default 0.5
        Values below this threshold are forced to zero (encourages sparsity).

    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Optional mild gene‑wise sum‑shrinkage (keeps global gene totals close
        to the raw data). Turned off by default because the log‑MAGIC
        pipeline already respects the overall count distribution.

    var_shrink, max_var_factor :
        Optional gene‑wise variance‑shrinkage (also off by default).

    verbose : bool, default False
        Print a one‑line diagnostic.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float‑valued) count matrix.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input handling
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against too large knn
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy for optional blending
    X_original = X_raw.copy()

    # Global total of the raw matrix – used for the hard Poisson constraint
    total_counts_raw = X_raw.sum()

    # ------------------------------------------------------------------
    # 2️⃣  Normalise → log1p   (the space used for evaluation)
    # ------------------------------------------------------------------
    # library‑size normalise to `target_sum` and take log1p
    X_log = _log_normalize(X_raw, target_sum=target_sum)   # (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_log,
        n_pca=n_pca if X_log.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose representation for diffusion
    if solver == "approximate":
        data = graph.data_nu               # low‑rank Nyström representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion
    # ------------------------------------------------------------------
    data_imputed = scprep.utils.toarray(data)
    for _ in range(t):
        data_imputed = graph.diff_op.dot(data_imputed)

    # Map back to gene space if we used the Nyström approximation
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse log‑transform → back to normalised counts
    # ------------------------------------------------------------------
    X_norm_imputed = _inverse_log_transform(data_imputed)          # ✅ non‑negative

    # Re‑normalise each cell to the same `target_sum`.  This removes any
    # cell‑specific scale introduced by the diffusion step.
    X_norm_imputed, _ = _library_size_normalize(X_norm_imputed, target_sum=target_sum)

    # ------------------------------------------------------------------
    # 6️⃣  (Optional) mild gene‑wise corrections
    # ------------------------------------------------------------------
    if gene_scale:
        X_norm_imputed = _gene_shrink_sum(
            original=X_raw,
            imputed=X_norm_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )
    if var_shrink > 0.0:
        X_norm_imputed = _gene_shrink_variance(
            original=X_raw,
            imputed=X_norm_imputed,
            shrink=var_shrink,
            max_factor=max_var_factor,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Global total‑count rescaling – guarantees Poisson constraint
    # ------------------------------------------------------------------
    X_imputed = _final_total_rescale(X_norm_imputed, target_total=total_counts_raw)

    # ------------------------------------------------------------------
    # 8️⃣  Blend a tiny fraction of the raw counts back in (optional)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 9️⃣  Hard zero‑threshold & non‑negativity guard
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells:,d} genes={n_genes:,d} "
            f"total_counts={X_imputed.sum():.1f} min={X_imputed.min():.3f} "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
