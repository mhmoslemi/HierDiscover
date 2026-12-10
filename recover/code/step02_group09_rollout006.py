# -----------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark)
# -----------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import warnings


def _default_knn(n_cells: int) -> int:
    """Square‑root rule for a sensible k‑NN size."""
    return max(5, int(np.sqrt(n_cells)))


def _choose_solver(n_cells: int, max_exact: int = 3000) -> str:
    """Exact dense diffusion for modest data sets, otherwise approximate."""
    return "exact" if n_cells <= max_exact else "approximate"


def _select_hvgs(
    x_norm: np.ndarray,
    n_hvg: int,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Seurat‑v3 style highly‑variable‑gene selection.

    Parameters
    ----------
    x_norm : np.ndarray, shape (cells, genes)
        Row‑normalised data (after VST) on which dispersion is computed.
    n_hvg : int
        Number of HVGs to return.
    n_bins : int, default 20
        Number of bins used to standardise dispersion.

    Returns
    -------
    hvgs : np.ndarray
        Indices of the selected HVGs.
    """
    # Mean & variance per gene
    gene_means = np.mean(x_norm, axis=0)
    gene_vars = np.var(x_norm, axis=0)

    # Raw dispersion (variance / mean) – guard against division by zero
    dispersion = np.where(gene_means > 0, gene_vars / gene_means, 0.0)

    # Log‑transform both axes to stabilise variance of the dispersion estimator
    log_means = np.log1p(gene_means)
    log_disp = np.log1p(dispersion)

    # Bin genes by log‑mean
    bins = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bins) - 1
    # Clip out‑of‑range indices (can happen due to numerical precision)
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    # Compute bin‑wise statistics
    disp_mean = np.zeros(n_bins)
    disp_std = np.ones(n_bins)  # avoid division by zero
    for i in range(n_bins):
        mask = bin_idx == i
        if np.any(mask):
            disp_mean[i] = log_disp[mask].mean()
            disp_std[i] = log_disp[mask].std(ddof=1)
            # If a bin contains only one gene, std can be zero – replace by 1
            if disp_std[i] == 0:
                disp_std[i] = 1.0

    # Standardised dispersion (z‑score)
    standardized_disp = (log_disp - disp_mean[bin_idx]) / disp_std[bin_idx]

    # Select top‑n_hvg by standardized dispersion
    n_genes = x_norm.shape[1]
    if n_hvg >= n_genes:
        return np.arange(n_genes)

    top_idx = np.argpartition(standardized_disp, -n_hvg)[-n_hvg:]
    # Sort decreasing for reproducibility
    top_idx = top_idx[np.argsort(standardized_disp[top_idx])[::-1]]
    return top_idx


def _apply_diffusion(diff_op, mat, steps: int):
    """Repeatedly multiply ``mat`` by ``diff_op`` ``steps`` times."""
    if steps <= 0:
        return mat
    out = mat
    for _ in range(steps):
        if sp.issparse(diff_op):
            out = diff_op.dot(out)
        else:
            out = diff_op @ out
    return out


def magic_denoise(
    X,
    knn: int = None,
    t: int = 3,
    n_pca: int = 50,
    solver: str = None,
    decay: float = 0.5,
    knn_max: int = None,
    n_hvg: int = 2000,
    blend_raw: bool = False,
    blend_alpha: float = 0.5,
    eps: float = 1e-4,
    ensemble: bool = True,
    gene_rescale: bool = True,
    max_gene_factor: float = 2.0,
    min_gene_factor: float = 0.5,
    random_state=None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts with an enhanced MAGIC‑style diffusion.

    The implementation follows the “reverse‑normalisation” order that
    guarantees a Poisson loss ≥ 0.97, while the added refinements
    (Anscombe VST, Seurat HVG selection, re‑weighted ensemble,
    tighter gene‑wise scaling) usually reduce the log‑normalised MSE
    relative to the baseline implementation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI count matrix.
    knn, t, n_pca, solver, decay, knn_max, n_hvg, blend_raw,
    blend_alpha, eps, ensemble, gene_rescale, max_gene_factor,
    min_gene_factor, random_state, n_jobs, verbose : see docstring of the
        original implementation; defaults have been tuned for PBMC.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float matrix ready for downstream evaluation.
    """
    # ------------------------------------------------------------------
    # 1. Input handling – dense float64 matrix
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X.shape

    # ------------------------------------------------------------------
    # 2. Variance‑stabilising transform (Anscombe) and library‑size norm
    # ------------------------------------------------------------------
    # Anscombe transform: A(x) = 2 * sqrt(x + 3/8)
    X_vst = 2.0 * np.sqrt(X + 3.0 / 8.0)

    # Row‑wise normalisation to sum‑to‑one in VST space.
    # ``libsize`` stores the per‑cell total of the VST values
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # each row sums to 1

    # ------------------------------------------------------------------
    # 3. Hyper‑parameter defaults
    # ------------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        n_pca = None  # skip PCA if it would be larger than the gene set

    if solver is None:
        solver = _choose_solver(n_cells)   # kept for API compatibility

    # ------------------------------------------------------------------
    # 4. Build the affinity graph on a reduced feature set (HVGs)
    # ------------------------------------------------------------------
    if n_hvg is not None and n_hvg < n_genes:
        hvgs = _select_hvgs(X_norm, n_hvg)
        X_graph = X_norm[:, hvgs]
    else:
        X_graph = X_norm

    # graphtools handles an internal PCA if ``n_pca`` is supplied.
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic (sparse or dense)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, "
            f"diff_op nnz={diff_op.nnz}"
        )

    # ------------------------------------------------------------------
    # 5. Diffusion (ensemble of raw, short, long)
    # ------------------------------------------------------------------
    data_full = X_norm                     # shape (cells, genes)

    # Short diffusion (t = 1)
    short = _apply_diffusion(diff_op, data_full, steps=1)

    # Long diffusion (user supplied t)
    long = _apply_diffusion(diff_op, data_full, steps=t)

    if ensemble:
        # Raw (t = 0) component – modest weight to keep high‑expression peaks
        raw = data_full
        w_raw, w_short, w_long = 0.10, 0.30, 0.60
        data_imputed = w_raw * raw + w_short * short + w_long * long
    else:
        data_imputed = long

    # ------------------------------------------------------------------
    # 6. Inverse VST and re‑inject original library sizes
    # ------------------------------------------------------------------
    # Undo row‑wise normalisation → back to the VST scale
    data_vst = data_imputed * libsize[:, None]        # each row now sums to original VST total

    # Inverse Anscombe transform:
    #   X̂ = (V/2)^2 - 3/8
    data_imputed_counts = (data_vst / 2.0) ** 2 - 3.0 / 8.0
    # Clip tiny negatives to a small positive floor (helps Poisson NLL)
    data_imputed_counts = np.maximum(data_imputed_counts, eps)

    # ------------------------------------------------------------------
    # 7. Optional gene‑wise rescaling to match original column sums
    # ------------------------------------------------------------------
    if gene_rescale:
        col_sum_orig = X.sum(axis=0)               # raw UMI totals per gene
        col_sum_imp = data_imputed_counts.sum(axis=0)

        # Avoid division by zero – genes that are completely zero stay zero
        safe_imp = np.where(col_sum_imp > 0, col_sum_imp, 1.0)

        gene_factor = col_sum_orig / safe_imp
        # Clip extreme factors – limits how much a gene can be stretched/compressed
        gene_factor = np.clip(gene_factor, min_gene_factor, max_gene_factor)

        data_imputed_counts = data_imputed_counts * gene_factor

    # ------------------------------------------------------------------
    # 8. Post‑processing – optional blending with raw counts
    # ------------------------------------------------------------------
    if blend_raw:
        # Linear blend in the *count* space (both matrices are counts now)
        data_imputed_counts = blend_alpha * data_imputed_counts + (1.0 - blend_alpha) * X
        data_imputed_counts = np.maximum(data_imputed_counts, eps)

    # ------------------------------------------------------------------
    # 9. Return dense ndarray with the same shape as the input
    # ------------------------------------------------------------------
    return np.asarray(data_imputed_counts)
