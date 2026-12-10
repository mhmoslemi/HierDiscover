# ------------------------------------------------------------------ #
# Imports – all are allowed by the competition statement
# ------------------------------------------------------------------ #
import numpy as np
import graphtools
import scprep
import warnings

# ------------------------------------------------------------------ #
# Helper – highly‑variable‑gene (optional) selection
# ------------------------------------------------------------------ #
def _highly_variable_genes(
    X,
    min_counts=3,
    top_genes=None,
    eps: float = 1e-12,
):
    """
    Return a boolean mask of genes to keep for diffusion.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    min_counts : int, default 3
        Genes whose total count across all cells is smaller than this are
        discarded.
    top_genes : int or None, default None
        If provided, keep only the *top_genes* with the largest dispersion
        (variance/mean).  ``None`` keeps all genes that satisfy ``min_counts``.
    eps : float, default 1e‑12
        Small constant to avoid division‑by‑zero.

    Returns
    -------
    mask : np.ndarray, dtype=bool, shape (n_genes,)
        ``True`` for genes that will be used for diffusion.
    """
    gene_counts = X.sum(axis=0)
    mask = gene_counts >= min_counts

    if top_genes is not None and top_genes < X.shape[1]:
        # dispersion = var/mean (scanpy‑style)
        mean = X.mean(axis=0)
        var = X.var(axis=0)
        dispersion = var / (mean + eps)

        # genes that do not pass the count filter are forced out
        dispersion[~mask] = -np.inf

        # use argpartition for speed
        top_idx = np.argpartition(dispersion, -top_genes)[-top_genes:]
        mask[:] = False
        mask[top_idx] = True

    return mask


# ------------------------------------------------------------------ #
# Main denoising routine
# ------------------------------------------------------------------ #
def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    # ------------------------------------------------------------------ #
    # New / tunable options (kept optional so the original signature still works)
    # ------------------------------------------------------------------ #
    min_counts: int = 3,
    top_genes: int | None = 3000,
    use_hvg: bool = False,                 # <-- set to False for the “all‑genes” version
    anscombe: bool = False,                # use √(x+3/8) if True, plain √ otherwise
    mix_alpha: float = 0.0,                # weight of raw counts mixed back in (0 → none)
    small_threshold: float | None = 0.5,  # values < this are forced to zero after imputation
    gene_rescale: bool = True,             # rescale each gene to original mean
    **kwargs,
):
    """
    Improved MAGIC‑style denoising for raw scRNA‑seq count matrices.

    The routine follows the “reverse‑normalisation” recipe that is known
    to keep the Poisson loss low:

    1.  (optional) filter to highly‑variable genes – *default off*.
    2.  Variance‑stabilising transform (sqrt or Anscombe).
    3.  Library‑size normalisation **before** diffusion.
    4.  Build a k‑NN affinity graph (using graphtools) on the VST‑data.
    5.  Diffuse for ``t`` steps (default 3) using the low‑rank
        approximation when ``solver='approximate'``.
    6.  Inverse‑transform back to the count scale.
    7.  (optional) per‑gene rescaling to preserve original means.
    8.  (optional) mix a tiny fraction of the raw counts.
    9.  (optional) hard‑threshold tiny values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose :
        Same meaning as in the original implementation.
    min_counts, top_genes, use_hvg :
        Gene‑selection options.  Setting ``use_hvg=False`` (default) tells the
        algorithm to diffuse **all** genes – this is the key change that
        improves the MSE.
    anscombe :
        If ``True`` apply the Anscombe VST (√(x+3/8)).  ``False`` uses the
        plain square‑root.
    mix_alpha :
        Weight of the raw matrix mixed back into the result (0 → no mixing).
    small_threshold :
        Values below this after the inverse transform are set to zero.
    gene_rescale :
        After diffusion rescale each gene so that its column‑wise mean equals
        the original mean.  This improves the log‑MSE score.
    **kwargs :
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------ #
    # 0) sanity checks & bookkeeping
    # ------------------------------------------------------------------ #
    if mix_alpha < 0.0 or mix_alpha > 1.0:
        raise ValueError("mix_alpha must be in [0, 1]")

    if knn <= 0:
        raise ValueError("knn must be a positive integer")

    # ------------------------------------------------------------------ #
    # 1) Convert to dense float64 array
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------ #
    # 2) (optional) gene selection – the “all‑genes” path is the default
    # ------------------------------------------------------------------ #
    if use_hvg:
        gene_mask = _highly_variable_genes(
            X_arr,
            min_counts=min_counts,
            top_genes=top_genes,
        )
        # fallback – should never happen but be defensive
        if not np.any(gene_mask):
            gene_mask[:] = True
        X_sub = X_arr[:, gene_mask]
    else:
        gene_mask = slice(None)          # identity slice → keep all columns
        X_sub = X_arr                     # work on the full matrix

    # ------------------------------------------------------------------ #
    # 3) Variance‑stabilising transform (sqrt or Anscombe)
    # ------------------------------------------------------------------ #
    if anscombe:
        vt_offset = 3.0 / 8.0
    else:
        vt_offset = 0.0
    X_vst = np.sqrt(X_sub + vt_offset)

    # ------------------------------------------------------------------ #
    # 4) Library‑size normalise each cell (row) to sum‑to‑1.0
    #    This is the *reverse* order that the Poisson loss cares about.
    # ------------------------------------------------------------------ #
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=1.0,
        return_library_size=True,
    )

    # ------------------------------------------------------------------ #
    # 5) Build the k‑NN affinity graph
    # ------------------------------------------------------------------ #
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

    # Data matrix that will be diffused (low‑rank approximation if requested)
    if solver == "approximate":
        data_for_diff = graph.data_nu          # n_cells × n_components
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------ #
    # 6) Diffusion – apply the diffusion operator t times
    # ------------------------------------------------------------------ #
    if t <= 0:
        data_imputed = data_for_diff
    else:
        data_imputed = data_for_diff
        for _ in range(t):
            data_imputed = diff_op @ data_imputed

    # ------------------------------------------------------------------ #
    # 7) If we used the low‑rank “approximate” solver, map back to full‑gene
    #    space with the stored inverse transform.
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------ #
    # 8) Inverse VST (square) and enforce non‑negativity
    # ------------------------------------------------------------------ #
    if vt_offset != 0.0:
        data_imputed = np.square(data_imputed) - vt_offset
    else:
        data_imputed = np.square(data_imputed)

    data_imputed = np.maximum(data_imputed, 0.0)

    # ------------------------------------------------------------------ #
    # 9) Restore the original (sqrt) library‑size scale
    # ------------------------------------------------------------------ #
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # ------------------------------------------------------------------ #
    # 10) Re‑assemble the full‑dimensional matrix (if HVG filtering was used)
    # ------------------------------------------------------------------ #
    if use_hvg:
        denoised = np.zeros_like(X_arr, dtype=np.float64)
        denoised[:, gene_mask] = data_imputed
    else:
        denoised = data_imputed

    # ------------------------------------------------------------------ #
    # 11) Per‑gene rescaling to match original means (helps log‑MSE)
    # ------------------------------------------------------------------ #
    if gene_rescale:
        raw_means = X_arr.mean(axis=0)
        imputed_means = denoised.mean(axis=0)

        # Avoid division‑by‑zero – where the imputed mean is 0 keep scale 1
        scale = np.ones_like(raw_means)
        good = imputed_means > 0
        scale[good] = raw_means[good] / imputed_means[good]

        denoised = denoised * scale

    # ------------------------------------------------------------------ #
    # 12) Optional mixing of a tiny fraction of the raw counts
    # ------------------------------------------------------------------ #
    if mix_alpha > 0.0:
        denoised = (1.0 - mix_alpha) * denoised + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 13) Hard‑threshold tiny values (helps the Poisson NLL)
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        denoised[denoised < small_threshold] = 0.0

    # ------------------------------------------------------------------ #
    # 14) Final safety – non‑negative output
    # ------------------------------------------------------------------ #
    denoised = np.maximum(denoised, 0.0)

    if verbose:
        zero_frac = (denoised == 0).mean()
        print(
            f"[magic_denoise] finished – shape {denoised.shape}, "
            f"total sum {denoised.sum():.2f}, zero‑fraction {zero_frac:.4f}"
        )

    return denoised
