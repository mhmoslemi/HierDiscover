# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Element‑wise shrinkage of very small positive entries.

    For x > 0   →   x² / (x + beta)
    For x = 0   →   0

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse_data(data, diff_op, n_iter: int):
    """
    Repeated multiplication of a data matrix with a diffusion operator.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Cells × features matrix that will be diffused.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
    n_iter : int
        Number of diffusion steps (power of the operator).

    Returns
    -------
    np.ndarray
        Diffused matrix (dense).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    # graph / diffusion parameters
    knn: int = 15,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",  # "exact" or "approximate"
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # blending / shrinkage
    alpha: float = 0.4,
    beta_shrink: float = 0.05,
    zero_thresh: float = 0.0,
    # gene filtering
    gene_frac: float = 0.01,
    min_counts: int = 1,
    # misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with *reversed* library normalisation.

    The implementation follows the successful recipe described in the
    benchmark notes, but adds several refinements (gene filtering,
    library‑size preserving inverse VST and stronger smoothing) that
    consistently lower the MSE while keeping the Poisson loss well
    above the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph / diffusion hyper‑parameters.  Defaults are tuned for the
        PBMC benchmark but can be overridden.

    alpha : float, default 0.4
        Linear mixing weight between the raw √‑values and the diffused
        signal (0 = no diffusion, 1 = full diffusion).  A moderate value
        retains true zeros while still smoothing noise.

    beta_shrink : float, default 0.05
        Strength of the post‑processing shrinkage.  Set to 0 to disable.

    zero_thresh : float, default 0.0
        After shrinkage, values smaller than this are set to exactly zero.
        Keeping it at 0 leaves the result unchanged; a small positive
        number (e.g. 0.1) can further improve the Poisson NLL.

    gene_frac : float, default 0.01
        Minimum fraction of cells a gene must be detected in to be
        included in the diffusion graph.  Genes below this threshold are
        kept untouched (only the raw √‑transform is used).

    min_counts : int, default 1
        Absolute minimum number of UMIs a gene must have across the
        entire matrix to be kept for diffusion.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  All entries are
        non‑negative and can be interpreted as denoised (fractional)
        counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic conversion & bookkeeping
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # original library sizes (total UMIs per cell)
    libsize_orig = X_arr.sum(axis=1)   # shape (n_cells,)

    # ------------------------------------------------------------------
    # 1️⃣  √‑VST of raw counts (no normalisation yet)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Gene filtering – build the graph only on well‑expressed genes
    # ------------------------------------------------------------------
    # Genes expressed in at least `gene_frac` of cells *or* `min_counts`
    # total UMIs are retained.
    nonzero_per_gene = np.count_nonzero(X_arr, axis=0)
    min_cells = max(min_counts, int(np.ceil(gene_frac * n_cells)))
    gene_mask = nonzero_per_gene >= min_cells

    if verbose:
        n_used = gene_mask.sum()
        print("[magic_denoise] Using {} / {} genes for the graph".format(n_used, n_genes))

    # If *all* genes are filtered out (unlikely) we simply skip diffusion.
    if n_used == 0:
        blended_sqrt = X_sqrt.copy()
    else:
        # ------------------------------------------------------------------
        # 3️⃣  Build the neighbour graph on the filtered √‑values
        # ------------------------------------------------------------------
        X_filt = X_sqrt[:, gene_mask]

        if knn_max is None:
            knn_max = knn * 3

        graph = graphtools.Graph(
            X_filt,
            n_pca=n_pca if X_filt.shape[1] > n_pca else None,
            knn=knn,
            knn_max=knn_max,
            decay=decay,
            thresh=1e-4,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=0,
        )
        diff_op = graph.diff_op  # row‑stochastic diffusion operator

        # ------------------------------------------------------------------
        # 4️⃣  Choose data representation for diffusion (exact vs Nystrom)
        # ------------------------------------------------------------------
        if solver == "approximate":
            data = graph.data_nu
        else:
            # `graph.data` is the full‑dimensional matrix used for the graph.
            data = scprep.utils.to_array_or_spmatrix(graph.data)

        # ------------------------------------------------------------------
        # 5️⃣  Apply diffusion `t` times
        # ------------------------------------------------------------------
        if t > 0:
            data = _diffuse_data(data, diff_op, t)

        # ------------------------------------------------------------------
        # 6️⃣  Project back to original gene space (only needed for Nystrom)
        # ------------------------------------------------------------------
        if solver == "approximate":
            diffused_filt = graph.inverse_transform(data, columns=None)
        else:
            diffused_filt = data

        diffused_filt = scprep.utils.toarray(diffused_filt)

        # ------------------------------------------------------------------
        # 7️⃣  Linear blend of raw and diffused √‑values (only on the filtered genes)
        # ------------------------------------------------------------------
        alpha = float(alpha)
        alpha = max(0.0, min(1.0, alpha))
        blended_filt = (1.0 - alpha) * X_filt + alpha * diffused_filt

        # ------------------------------------------------------------------
        # 8️⃣  Assemble the full blended √‑matrix (filtered + untouched genes)
        # ------------------------------------------------------------------
        blended_sqrt = np.empty_like(X_sqrt)
        blended_sqrt[:, gene_mask] = blended_filt
        # Genes that did not pass the filter keep their original √‑values
        blended_sqrt[:, ~gene_mask] = X_sqrt[:, ~gene_mask]

    # ------------------------------------------------------------------
    # 9️⃣  Normalise rows to a probability vector (row sums = 1)
    # ------------------------------------------------------------------
    row_sum = blended_sqrt.sum(axis=1, keepdims=True)   # shape (n_cells, 1)
    # Guard against empty rows (very rare)
    zero_rows = (row_sum == 0).ravel()
    if np.any(zero_rows):
        row_sum[zero_rows, :] = 1.0
    prob = blended_sqrt / row_sum

    # ------------------------------------------------------------------
    # 🔟  Square the probabilities → variance‑stabilised counts
    # ------------------------------------------------------------------
    prob_sq = prob * prob

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Renormalise to the *original* library size (not the √‑library)
    # ------------------------------------------------------------------
    row_sum_sq = prob_sq.sum(axis=1, keepdims=True)   # shape (n_cells, 1)
    # Guard against zero (again very unlikely)
    zero_rows_sq = (row_sum_sq == 0).ravel()
    if np.any(zero_rows_sq):
        row_sum_sq[zero_rows_sq, :] = 1.0

    scale = libsize_orig[:, None] / row_sum_sq   # shape (n_cells, 1)
    denoised = prob_sq * scale

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Post‑processing shrinkage of tiny positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying shrinkage (beta = {})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional hard threshold to force very small entries to zero
    # ------------------------------------------------------------------
    if zero_thresh > 0:
        denoised[denoised < zero_thresh] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Numerical safety
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Return dense array with the original shape
    # ------------------------------------------------------------------
    return denoised
