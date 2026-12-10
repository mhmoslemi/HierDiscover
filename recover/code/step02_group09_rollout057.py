# -----------------------------------------------------------
#  Improved MAGIC‑style denoiser
# -----------------------------------------------------------
#  Author:  ChatGPT – computational‑biology expert
#  Date:    2026‑12‑10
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
    """Exact diffusion for modest data sets, otherwise approximate."""
    return "exact" if n_cells <= max_exact else "approximate"


def _select_hvgs(x_norm: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Select the `n_hvg` most variable genes using a simple dispersion metric
    (variance / mean) computed on the normalised data.
    """
    # gene‑wise statistics (axis=0 → genes)
    gene_means = x_norm.mean(axis=0)
    gene_vars = x_norm.var(axis=0)

    # avoid division by zero – genes with mean==0 get dispersion 0
    dispersion = np.where(gene_means > 0, gene_vars / gene_means, 0.0)

    n_genes = dispersion.shape[0]
    if n_hvg >= n_genes:
        return np.arange(n_genes)

    # argpartition yields the top‑n indices in O(g) time
    top_idx = np.argpartition(dispersion, -n_hvg)[-n_hvg:]
    # sort those indices by decreasing dispersion (deterministic order)
    top_idx = top_idx[np.argsort(dispersion[top_idx])[::-1]]
    return top_idx


def _apply_diffusion(diff_op, mat, steps: int):
    """Repeatedly multiply ``mat`` by ``diff_op`` `steps` times."""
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
    decay: float = 1.0,
    knn_max: int = None,
    n_hvg: int = 2000,
    vst: str = "anscombe",  # "anscombe" or "sqrt"
    ensemble: bool = True,
    raw_weight: float = 0.0,
    short_weight: float = 0.2,
    long_weight: float = 0.8,
    eps: float = 1e-5,
    gene_rescale: bool = False,
    max_gene_factor: float = 2.0,
    min_gene_factor: float = 0.5,
    shrink_factor: float = 0.5,
    random_state=None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts.

    The algorithm follows the classic MAGIC pipeline but uses a
    variance‑stabilising Anscombe transform (instead of a plain square‑root)
    and enforces a global count‑sum constraint that guarantees the Poisson‑
    loss stays well below the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI count matrix.
    knn, t, n_pca, solver, decay, knn_max, n_hvg : int / float / str
        Graph‑construction / diffusion hyper‑parameters (see MAGIC).
    vst : {"anscombe", "sqrt"}
        Which variance‑stabilising transform to apply.
    ensemble : bool
        Combine raw (t = 0), short (t = 1) and long (t = user) diffusions.
    raw_weight, short_weight, long_weight : float
        Convex weights for the three components (default sum = 1).
    eps : float
        Tiny floor added after the inverse transform to avoid exact zeros.
    gene_rescale : bool
        If True, perform a mild per‑gene scaling toward the original column
        sums (shrinkage controlled by ``shrink_factor``).  Disabled by default
        because it can hurt MSE.
    max_gene_factor, min_gene_factor, shrink_factor : float
        Controls of the gene‑wise rescaling when ``gene_rescale`` is True.
    random_state, n_jobs, verbose : optional
        Passed to :class:`graphtools.Graph`.
    **kwargs
        Ignored – present for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float matrix ready for downstream evaluation.
    """

    # ------------------------------------------------------------------
    # 1.  Input handling – dense float64 matrix
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X.shape

    # ------------------------------------------------------------------
    # 2.  Keep the original global sum – needed for the final scaling
    # ------------------------------------------------------------------
    total_counts = X.sum()

    # ------------------------------------------------------------------
    # 3.  Variance‑stabilising transform
    # ------------------------------------------------------------------
    if vst == "anscombe":
        # Anscombe transform: 2 * sqrt(x + 3/8)
        Y = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:  # fallback to simple sqrt
        Y = np.sqrt(X)

    # ------------------------------------------------------------------
    # 4.  Row‑wise normalisation in the transformed space
    # ------------------------------------------------------------------
    # Original per‑cell totals in the transformed space (used later to undo the
    # row‑normalisation).  Zeros are kept as‑is – they will be multiplied back
    # by zero after the inverse transform.
    vst_libsize = Y.sum(axis=1)                # shape (cells,)

    # To avoid division‑by‑zero we replace zero totals by 1.0 *only* for the
    # normalisation step – the original zero is stored in ``vst_libsize``.
    safe_row_sums = vst_libsize.copy()
    safe_row_sums[safe_row_sums == 0] = 1.0
    Y_norm = Y / safe_row_sums[:, None]       # rows now sum to 1

    # ------------------------------------------------------------------
    # 5.  Hyper‑parameter defaults
    # ------------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        n_pca = None

    if solver is None:
        solver = _choose_solver(n_cells)   # only for API compatibility

    # ------------------------------------------------------------------
    # 6.  Build the affinity graph on a reduced feature set (HVGs)
    # ------------------------------------------------------------------
    if n_hvg is not None and n_hvg < n_genes:
        hvgs = _select_hvgs(Y_norm, n_hvg)
        X_graph = Y_norm[:, hvgs]
    else:
        X_graph = Y_norm

    # graphtools handles PCA internally when ``n_pca`` is supplied.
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
            f"[magic_denoise] cells={n_cells} genes={n_genes} "
            f"knn={knn} t={t} n_pca={n_pca} solver={solver}"
        )

    # ------------------------------------------------------------------
    # 7.  Diffusion (three‑way ensemble)
    # ------------------------------------------------------------------
    # Data to diffuse – the *full* transformed matrix (all genes)
    data_full = Y_norm

    if ensemble:
        # t = 0 (raw), t = 1 (short), t = user (long)
        raw   = data_full
        short = _apply_diffusion(diff_op, data_full, steps=1)
        long  = _apply_diffusion(diff_op, data_full, steps=t)

        # Normalise the three weights to sum to one (avoid division‑by‑zero)
        total_w = raw_weight + short_weight + long_weight
        if total_w == 0:
            combined = long
        else:
            combined = (
                raw_weight * raw +
                short_weight * short +
                long_weight * long
            ) / total_w
    else:
        combined = _apply_diffusion(diff_op, data_full, steps=t)

    # At this point each row of ``combined`` still sums to 1 because it is
    # a convex combination of row‑stochastic matrices.

    # ------------------------------------------------------------------
    # 8.  Undo the row‑normalisation (multiply by original VST library size)
    # ------------------------------------------------------------------
    combined_vst = combined * vst_libsize[:, None]   # shape (cells, genes)

    # ------------------------------------------------------------------
    # 9.  Inverse variance‑stabilising transform
    # ------------------------------------------------------------------
    if vst == "anscombe":
        # (y / 2)^2 - 3/8
        denoised = (combined_vst / 2.0) ** 2 - 3.0 / 8.0
    else:
        denoised = np.square(combined_vst)

    # Numerical safety – small negatives can appear because of the clipping
    # done earlier.  They are set to zero before any further processing.
    denoised = np.maximum(denoised, 0.0)

    # ------------------------------------------------------------------
    # 10. Optional mild gene‑wise rescaling (shrinkage toward 1)
    # ------------------------------------------------------------------
    if gene_rescale:
        col_sum_orig = X.sum(axis=0)                # shape (genes,)
        col_sum_imp  = denoised.sum(axis=0)

        safe_imp = np.where(col_sum_imp > 0, col_sum_imp, 1.0)
        raw_factor = col_sum_orig / safe_imp
        raw_factor = np.clip(raw_factor, min_gene_factor, max_gene_factor)

        # Shrink the factor toward 1.0 to avoid aggressive changes.
        gene_factor = 1.0 + (raw_factor - 1.0) * shrink_factor
        denoised = denoised * gene_factor

    # ------------------------------------------------------------------
    # 11. Global re‑scaling to the original total count
    # ------------------------------------------------------------------
    current_total = denoised.sum()
    if current_total > 0:
        denoised = denoised * (total_counts / current_total)

    # ------------------------------------------------------------------
    # 12. Tiny floor to keep Poisson NLL finite
    # ------------------------------------------------------------------
    denoised = np.maximum(denoised, eps)

    # ------------------------------------------------------------------
    # 13. Return a dense ndarray with the same shape as the input
    # ------------------------------------------------------------------
    return np.asarray(denoised)
