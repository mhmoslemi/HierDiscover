import numpy as np
import graphtools
import scprep
import scanpy as sc  # imported for side‑effects only
import scipy.sparse as sp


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

    if top_genes is not None and top_genes < X.shape[1]:
        mean = X.mean(axis=0)
        var = X.var(axis=0)
        dispersion = var / (mean + eps)
        dispersion[~mask] = -np.inf
        top_idx = np.argpartition(dispersion, -top_genes)[-top_genes:]
        mask[:] = False
        mask[top_idx] = True
    return mask


def magic_denoise(
    X,
    knn=30,
    t=2,
    n_pca=50,
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    mix_alpha=0.05,
    small_threshold=0.5,
    min_counts=3,
    top_genes=3000,
    anscombe=True,
    gene_rescale=True,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC‑style) algorithm.

    This implementation respects the *reversed normalisation* order that
    maximises the Poisson metric:

    1.  Apply a variance‑stabilising Anscombe (√(x+3/8)) transform.
    2.  Library‑size normalise **only the transformed data** that is used for
        graph construction.
    3.  Build a k‑NN affinity graph on the normalised VST data (restricted to
        highly‑variable genes).
    4.  Diffuse the **raw counts** with the graph operator (all genes are
        diffused, not just the HVGs).
    5.  Optionally rescale gene means, mix a tiny fraction of the original
        counts, and zero‑out values below ``small_threshold``.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose :
        Same meaning as in the original implementation.
    mix_alpha : float in [0, 1] (default 0.05)
        Weight for mixing the raw counts back into the denoised matrix.
    small_threshold : float or None (default 0.5)
        Values below this after diffusion are set to zero.
    min_counts : int (default 3)
        Minimum total count a gene must have to be considered for diffusion.
    top_genes : int or None (default 3000)
        Number of most‑dispersed genes kept for graph construction.
    anscombe : bool (default True)
        Use the Anscombe transform √(x+3/8) instead of plain √x.
    gene_rescale : bool (default True)
        After diffusion, rescale each gene so that its mean equals the original
        mean (helps the log‑MSE metric).
    **kwargs :
        Ignored (kept for backward compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------ #
    # 1) Convert to dense float64 (required for the diffusion steps)
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------ #
    # 2) Gene selection – highly variable genes (used only for the graph)
    # ------------------------------------------------------------------ #
    gene_mask = _highly_variable_genes(
        X_arr,
        min_counts=min_counts,
        top_genes=top_genes,
    )
    # Fallback – if everything is filtered out we keep everything
    if not np.any(gene_mask):
        gene_mask[:] = True

    # ------------------------------------------------------------------ #
    # 3) Variance stabilising transform (Anscombe) – for graph construction
    # ------------------------------------------------------------------ #
    offset = 3.0 / 8.0 if anscombe else 0.0
    X_vst = np.sqrt(X_arr[:, gene_mask] + offset)

    # Normalise the VST data *only* for the neighbour graph (sum = 1 per cell)
    X_vst_norm = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=1.0,               # each cell → sum 1.0
        return_library_size=False,
    )

    # ------------------------------------------------------------------ #
    # 4) Build the affinity graph on the VST‑normalised HVG matrix
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_vst_norm,
        n_pca=n_pca if X_vst_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )
    diff_op = graph.diff_op   # usually a (sparse) row‑stochastic matrix

    # ------------------------------------------------------------------ #
    # 5) Diffuse the **raw** count matrix (all genes) with the diffusion op
    # ------------------------------------------------------------------ #
    data_imputed = X_arr.copy()                # start from the raw counts

    if t > 0:
        # Small graphs → dense power is cheap
        if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
            if verbose:
                print("[magic_denoise] dense matrix_power (t={})".format(t))
            diff_op_t = np.linalg.matrix_power(diff_op, t)
            data_imputed = diff_op_t @ data_imputed
        else:
            # Sparse iterative multiplication (fast for typical knn graphs)
            if verbose:
                print("[magic_denoise] iterative diffusion (t={})".format(t))
            for _ in range(t):
                data_imputed = diff_op @ data_imputed

    # Numerical safety – diffusion can produce tiny negatives because of
    # floating‑point error.
    np.maximum(data_imputed, 0.0, out=data_imputed)

    # ------------------------------------------------------------------ #
    # 6) Optional per‑gene mean rescaling (helps the log‑MSE metric)
    # ------------------------------------------------------------------ #
    if gene_rescale:
        raw_means = X_arr.mean(axis=0)
        imputed_means = data_imputed.mean(axis=0)
        # Avoid division by zero
        scale_factors = np.ones_like(raw_means)
        good = imputed_means > 0
        scale_factors[good] = raw_means[good] / imputed_means[good]
        data_imputed = data_imputed * scale_factors

    # ------------------------------------------------------------------ #
    # 7) Mix a small fraction of the original raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------ #
    if mix_alpha > 0.0:
        if not 0.0 <= mix_alpha <= 1.0:
            raise ValueError("mix_alpha must be between 0 and 1")
        data_imputed = (1.0 - mix_alpha) * data_imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 8) Hard‑threshold tiny values (remove spurious noise)
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        data_imputed[data_imputed < small_threshold] = 0.0

    # Final safety net
    np.maximum(data_imputed, 0.0, out=data_imputed)

    if verbose:
        print("[magic_denoise] finished – total sum {:.2f}".format(data_imputed.sum()))

    return data_imputed
