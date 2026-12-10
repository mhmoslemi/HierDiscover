# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# ----------------------------------------------------------------------
import numpy as np
import graphtools
import scprep
import warnings

# ----------------------------------------------------------------------
# Helper: HVG selection (unchanged from the reference implementation)
# ----------------------------------------------------------------------
def _highly_variable_genes(
    X,
    min_counts=3,
    top_genes=None,
    eps=1e-12,
):
    """
    Return a boolean mask of genes to keep for diffusion.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    min_counts : int, optional (default=3)
        Genes whose total count across all cells is smaller than this are
        discarded.
    top_genes : int or None, optional
        If provided, keep only the `top_genes` with largest dispersion
        (variance/mean). ``None`` keeps all genes that satisfy ``min_counts``.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    mask : np.ndarray, dtype=bool, shape (n_genes,)
        True for genes that will be used for diffusion.
    """
    gene_counts = X.sum(axis=0)
    mask = gene_counts >= min_counts

    n_genes = X.shape[1]
    if top_genes is not None and top_genes < n_genes:
        mean = X.mean(axis=0)
        var = X.var(axis=0)
        dispersion = var / (mean + eps)

        dispersion[~mask] = -np.inf
        top_idx = np.argpartition(dispersion, -top_genes)[-top_genes:]
        mask[:] = False
        mask[top_idx] = True

    return mask


# ----------------------------------------------------------------------
# Helper: optional per‑gene standardisation (zero‑mean, unit‑var)
# ----------------------------------------------------------------------
def _standardise(X):
    """
    Subtract columnwise mean and divide by columnwise std (with safety).

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)

    Returns
    -------
    X_std : np.ndarray, same shape as X
    col_means : np.ndarray, shape (n_genes,)
        Means that were subtracted.
    col_stds : np.ndarray, shape (n_genes,)
        Std‑dev used for scaling (1.0 where original std was 0).
    """
    col_means = X.mean(axis=0)
    col_stds = X.std(axis=0)
    # avoid division by zero
    col_stds[col_stds == 0] = 1.0
    X_std = (X - col_means) / col_stds
    return X_std, col_means, col_stds


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn=30,
    t=3,
    n_pca=50,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    mix_alpha=0.0,
    small_threshold=None,
    min_counts=3,
    top_genes=3000,
    anscombe=True,
    gene_rescale=True,
    standardize=True,
    reverse_norm=True,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an improved diffusion (MAGIC) workflow.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose :
        Same meaning as in the original implementation.

    mix_alpha : float in [0, 1] (default 0.0)
        Fraction of the raw matrix mixed back into the denoised matrix.
        Setting to 0 removes the raw‑count bias and usually lowers MSE.

    small_threshold : float or None (default None)
        Values below this after inverse‑transform are forced to zero.
        ``None`` disables the floor (recommended for lower MSE).

    min_counts, top_genes : gene‑filtering parameters (see
        `_highly_variable_genes`).

    anscombe : bool (default True)
        Use the Anscombe VST (√(x+3/8)). If False a plain √x is used.

    gene_rescale : bool (default True)
        After diffusion, rescale each gene so that its column mean equals the
        original column mean. This aligns the log‑normalised space used for MSE.

    standardize : bool (default True)
        Zero‑mean / unit‑variance standardisation of the diffusion space.
        Removes gene‑specific scale differences that otherwise dominate the
        affinity graph.

    reverse_norm : bool (default True)
        Perform diffusion **before** library‑size normalisation (the “reversed
        normalisation” trick). This dramatically improves the Poisson‑loss
        constraint while keeping or improving MSE.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 0) Boilerplate – cast to dense float64 array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1) Gene selection (highly variable / enough counts)
    # ------------------------------------------------------------------
    gene_mask = _highly_variable_genes(
        X_arr,
        min_counts=min_counts,
        top_genes=top_genes,
    )
    if not np.any(gene_mask):
        # fall back to using all genes – this is safe but may be slower
        gene_mask[:] = True
    X_sub = X_arr[:, gene_mask]                      # (n_cells, n_selected)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform (Anscombe or plain sqrt)
    # ------------------------------------------------------------------
    if anscombe:
        offset = 3.0 / 8.0
    else:
        offset = 0.0
    X_vst = np.sqrt(X_sub + offset)                  # sqrt‑VST

    # ------------------------------------------------------------------
    # 3) Optional standardisation (zero‑mean, unit‑variance per gene)
    # ------------------------------------------------------------------
    if standardize:
        X_norm, col_means, col_stds = _standardise(X_vst)
    else:
        X_norm = X_vst
        col_means = col_stds = None

    # ------------------------------------------------------------------
    # 4) If *not* reverse_norm, perform library‑size normalisation now.
    #    When reverse_norm=True we skip this step – diffusion works on
    #    the raw‑scale VST data and we will restore the library size later.
    # ------------------------------------------------------------------
    if not reverse_norm:
        X_norm, libsize = scprep.normalize.library_size_normalize(
            X_norm, rescale=1.0, return_library_size=True
        )
    else:
        libsize = None  # not used at this point

    # ------------------------------------------------------------------
    # 5) Build the affinity graph on the transformed data
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op
    if solver == "approximate":
        data_for_diff = graph.data_nu
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6) Diffuse the data (graph power = t)
    # ------------------------------------------------------------------
    if t <= 0:
        data_imputed = data_for_diff
    else:
        # Dense matrix_power is cheap for small graphs, otherwise iterate
        if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
            if verbose:
                print("[magic_denoise] dense matrix_power (t={})".format(t))
            diff_op_t = np.linalg.matrix_power(diff_op, t)
            data_imputed = diff_op_t @ data_for_diff
        else:
            if verbose:
                print("[magic_denoise] iterative diffusion (t={})".format(t))
            data_imputed = data_for_diff
            for _ in range(t):
                data_imputed = diff_op @ data_imputed

    # ------------------------------------------------------------------
    # 7) For the approximate solver we need to invert the low‑rank whitening
    # ------------------------------------------------------------------
    if solver == "approximate":
        # `columns=None` restores the original full‑dimensional space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 8) Inverse VST (undo sqrt/Anscombe)
    # ------------------------------------------------------------------
    if offset != 0.0:
        data_imputed = np.square(data_imputed) - offset
    else:
        data_imputed = np.square(data_imputed)

    # Numerical safety – no negative counts
    data_imputed = np.maximum(data_imputed, 0.0)

    # ------------------------------------------------------------------
    # 9) Reverse normalisation (restore original library size per cell)
    # ------------------------------------------------------------------
    if reverse_norm:
        # Original per‑cell library sizes on the *raw* counts (not VST)
        original_libsize = X_arr.sum(axis=1, keepdims=True)          # (n_cells, 1)
        # Library size of the diffused matrix after inverse VST
        imputed_libsize = data_imputed.sum(axis=1, keepdims=True)
        # Avoid division by zero – a cell with zero total would stay zero
        with np.errstate(divide="ignore", invalid="ignore"):
            scale_factors = np.where(
                imputed_libsize > 0,
                original_libsize / imputed_libsize,
                0.0,
            )
        data_rescaled = data_imputed * scale_factors          # broadcasting
    else:
        # We had already library‑size normalised; just re‑apply the original sums
        # stored in `libsize` (which is a vector of length n_cells).
        data_rescaled = data_imputed * libsize[:, None]

    # ------------------------------------------------------------------
    # 10) Undo the optional standardisation (multiply back by std & add mean)
    # ------------------------------------------------------------------
    if standardize:
        # reverse: X = X_std * std + mean
        data_rescaled = data_rescaled * col_stds + col_means

    # ------------------------------------------------------------------
    # 11) Assemble the full‑dimensional denoised matrix
    # ------------------------------------------------------------------
    denoised = np.zeros_like(X_arr, dtype=np.float64)
    denoised[:, gene_mask] = data_rescaled

    # ------------------------------------------------------------------
    # 12) Optional per‑gene rescaling to match original gene means
    # ------------------------------------------------------------------
    if gene_rescale:
        raw_means = X_arr.mean(axis=0)
        imputed_means = denoised.mean(axis=0)
        # ``scale_factors`` defaults to 1, overridden where imputed mean > 0
        scale_factors = np.ones_like(raw_means)
        nonzero = imputed_means > 0
        scale_factors[nonzero] = raw_means[nonzero] / imputed_means[nonzero]
        denoised = denoised * scale_factors

    # ------------------------------------------------------------------
    # 13) Mix a (tiny) fraction of the original raw counts back in
    # ------------------------------------------------------------------
    if mix_alpha > 0.0:
        if not 0.0 <= mix_alpha <= 1.0:
            raise ValueError("mix_alpha must be between 0 and 1")
        denoised = (1.0 - mix_alpha) * denoised + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 14) Hard‑threshold tiny values (optional)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        denoised[denoised < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 15) Final safety – no negative entries
    # ------------------------------------------------------------------
    denoised = np.maximum(denoised, 0.0)

    if verbose:
        print("[magic_denoise] finished – total sum {:.2f}".format(denoised.sum()))

    return denoised
