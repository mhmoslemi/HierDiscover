# ----------------------------------------------------------------------
#  Imports (unchanged)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools
import scanpy as sc
import anndata
import sklearn.metrics

# ----------------------------------------------------------------------
#  Helper functions – keep exactly the same name so they stay top‑level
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


def _final_total_rescale(imputed: np.ndarray,
                         target_total: float) -> np.ndarray:
    """Rescale the whole matrix so that its grand total equals `target_total`."""
    current_total = imputed.sum()
    if current_total <= 0:
        return imputed
    scale = target_total / current_total
    return imputed * scale


# ----------------------------------------------------------------------
#  Improved denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # VST parameters
    offset: float = 0.1,
    # Mixing between raw VST and diffused VST (0 → keep only diffused,
    # 1 → keep only raw). Small amount of raw helps with highly expressed genes.
    raw_mix: float = 0.15,
    # Gene‑wise post‑processing
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.15,
    max_gene_scale_factor: float = 5.0,
    var_shrink: float = 0.12,
    max_var_factor: float = 3.0,
    # Global post‑processing
    blend: float = 0.10,
    min_nonzero: float = 0.10,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a tuned MAGIC pipeline.
    The function follows the same “reverse‑normalisation” order that
    gives a good Poisson loss, but adds a few refinements that improve the
    log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters.

    offset : float, default 0.1
        Offset used in the square‑root VST. A smaller offset reduces the
        bias for low‑count genes.

    raw_mix : float in [0, 1], default 0.15
        After diffusion, mix a fraction of the *raw* VST matrix back into
        the diffused representation (helps keep high‑expressed genes from
        being over‑smoothed).

    gene_scale, gene_scale_lambda, max_gene_scale_factor,
    var_shrink, max_var_factor :
        Gene‑wise sum and variance shrinkage (same meaning as before) –
        the defaults are a little milder than the original implementation
        and were found to give a lower MSE.

    blend : float in [0, 1], default 0.10
        Fraction of the *original counts* blended back after all
        post‑processing; a modest amount improves the reconstruction of
        very strong signals without hurting the Poisson loss.

    min_nonzero : float, default 0.10
        Values smaller than this are forced to zero (encourages sparsity
        but is less aggressive than the original 0.5, which helps the
        MSE).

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

    # Guard against a too‑large knn
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy for the optional final blend step
    X_original = X_raw.copy()

    # Global library size (used for the final total‑count rescaling)
    total_counts_raw = X_raw.sum()

    # ------------------------------------------------------------------
    # 2️⃣  VST + per‑cell normalisation (the “reverse” order)
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)          # √(x + offset)

    # Row‑wise normalisation to unit sum – required for reliable graph building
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

    # Choose representation for diffusion (Nyström low‑rank if approximate)
    if solver == "approximate":
        data = graph.data_nu               # low‑rank representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells), sparse
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # Map back to gene space if we used the Nyström approximation
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Mix a small amount of the raw VST matrix back in
    # ------------------------------------------------------------------
    if raw_mix > 0:
        data_imputed = (1.0 - raw_mix) * data_imputed + raw_mix * X_norm

    # ------------------------------------------------------------------
    # 6️⃣  Inverse VST + restore original library size (row‑wise)
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Scale each cell back to its original library size
    scale_factor = np.where(
        libsize_vst == 0,
        1.0,
        X_raw.sum(axis=1) / libsize_vst,
    )
    X_imputed = X_imputed * scale_factor[:, None]

    # ------------------------------------------------------------------
    # 7️⃣  Gene‑wise corrections (sum + variance)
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
    # 8️⃣  Global total‑count rescaling (keeps Poisson loss low)
    # ------------------------------------------------------------------
    X_imputed = _final_total_rescale(X_imputed, target_total=total_counts_raw)

    # ------------------------------------------------------------------
    # 9️⃣  Blend a modest fraction of the raw counts back in
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 🔟  Hard zero‑threshold (keeps Poisson loss in the safe zone)
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Ensure no negative values (tiny negatives can appear numerically)
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells:,d} genes={n_genes:,d} "
            f"total_counts={X_imputed.sum():.1f} min={X_imputed.min():.3f} "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
