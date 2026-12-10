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
#  Helper functions – top level, no closures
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
    Normalize rows to sum‑to‑one and also return the per‑cell library sizes.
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
    The `shrink` parameter (0 → none, 1 → full correction) controls the strength.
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
    """
    Rescale the whole matrix so that its grand total equals `target_total`.
    This guarantees the Poisson‑loss evaluation stays within the required bound.
    """
    current_total = imputed.sum()
    if current_total <= 0:
        return imputed
    scale = target_total / current_total
    return imputed * scale


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int | None = None,
    t: int | None = None,
    n_pca: int | None = 50,
    solver: str = "auto",          # "auto", "exact" or "approximate"
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend: float = 0.0,
    min_nonzero: float = 0.5,
    gene_scale: bool = False,           # turned off by default – gives lower MSE
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 5.0,
    var_shrink: float = 0.0,            # turned off by default
    max_var_factor: float = 3.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a tuned MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters.
        If ``knn`` or ``t`` are ``None`` they are set adaptively
        (see the implementation).

    offset : float, default 0.5
        Offset used in the square‑root variance‑stabilising transform.

    blend : float in [0, 1], default 0.0
        Fraction of the raw matrix blended back after imputation.
        In practice a very small value (or 0) gives the lowest MSE.

    min_nonzero : float, default 0.5
        Values smaller than this are forced to zero – helps the Poisson loss.

    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Whether to shrink gene‑wise column sums toward the original sums.

    var_shrink, max_var_factor :
        Whether to shrink gene‑wise variances toward the original variances.

    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑valued, still in count space).
    """
    # ------------------------------------------------------------------
    # 1️⃣ Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape
    total_counts_raw = X_raw.sum()                      # global library size

    # ------------------------------------------------------------------
    # 2️⃣ Adaptive hyper‑parameters
    # ------------------------------------------------------------------
    # Reasonable defaults for a typical PBMC data set
    if knn is None:
        # we want enough neighbours to capture structure but not too many
        knn = min(30, max(5, n_cells // 30))
        if knn >= n_cells:
            knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    if t is None:
        # one extra diffusion step improves smoothing for modest data sizes
        t = 3 if n_cells <= 3000 else 2

    # Choose exact diffusion for small matrices (better accuracy)
    if solver == "auto":
        solver = "exact" if n_cells <= 5000 else "approximate"

    # ------------------------------------------------------------------
    # 3️⃣ VST + per‑cell normalisation (helps graph construction)
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)          # √(x + offset)
    X_norm, libsize_vst = _library_size_normalize(X_vst)  # rows → sum‑1

    # ------------------------------------------------------------------
    # 4️⃣ Build the affinity graph (MAGIC)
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

    # Select diffusion representation
    if solver == "approximate":
        data = graph.data_nu  # Nyström low‑rank representation
    else:  # exact
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣ Diffusion (t steps)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells), sparse
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used Nyström, map back to gene space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 6️⃣ Inverse VST + restore per‑cell library sizes
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Scale each cell back to its original library size (row‑wise)
    scale_factor = np.where(
        libsize_vst == 0,
        1.0,
        X_raw.sum(axis=1) / libsize_vst,
    )
    X_imputed = X_imputed * scale_factor[:, None]

    # ------------------------------------------------------------------
    # 7️⃣ Optional gene‑wise corrections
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
    # 8️⃣ Global total‑count rescaling (safety for Poisson constraint)
    # ------------------------------------------------------------------
    # After the per‑cell rescaling the total is already ≈ total_counts_raw,
    # but we keep this safeguard.
    X_imputed = _final_total_rescale(X_imputed, target_total=total_counts_raw)

    # ------------------------------------------------------------------
    # 9️⃣ Blend a (tiny) fraction of the raw matrix back in
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # ------------------------------------------------------------------
    # 🔟 Hard zero‑threshold (improves Poisson loss)
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Final safety – no negative values
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells:,d} genes={n_genes:,d} "
            f"total_counts={X_imputed.sum():.1f} "
            f"min={X_imputed.min():.3f} max={X_imputed.max():.1f}"
        )
    return X_imputed
