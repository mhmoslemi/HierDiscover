# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


def _select_hvg(X_norm, n_hvg):
    """Return column indices of the `n_hvg` most variable genes (variance on the √‑space)."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # variance across cells, ignore NaNs
    variances = np.var(X_norm, axis=0)
    # ``np.argpartition`` is O(n) and returns the n_hvg largest variances
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data, diff_op, n_iter):
    """Repeatedly apply the row‑stochastic diffusion operator."""
    out = data
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink very small positive entries while leaving larger ones untouched.
    Mapping for 0 < x < thresh:   x → x²/(x+β).  Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    out[large_mask] = X[large_mask]
    return out


def magic_denoise(
    X,
    knn=10,
    t=3,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=3000,
    beta_shrink=0.08,
    shrink_thresh=0.5,
    alpha=0.6,
    scale_genes=True,
    gene_scaling=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced, reversed‑normalisation
    MAGIC diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, default 10
        Number of nearest‑neighbour cells used to build the graph.
    t : int, default 3
        Diffusion power (i.e. number of successive applications of the transition matrix).
    n_pca : int, default 50
        Dimensionality of the PCA subspace used by ``graphtools.Graph``. ``None`` disables PCA.
    decay : float, default 1.0
        Decay factor for the Gaussian kernel in graph construction.
    knn_max : int or None, default ``knn*3``
        Upper bound on neighbours examined during graph building (speed/accuracy trade‑off).
    random_state : int or None, optional
        Random seed for reproducibility of the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    n_hvg : int, default 3000
        Number of highly‑variable genes used for graph construction.
        Set to ``None`` or ``0`` to use all genes.
    beta_shrink : float, default 0.08
        Strength of the conditional shrinkage applied to very small values.
        Set to 0 to disable the step completely.
    shrink_thresh : float, default 0.5
        Upper bound for values that are considered “small’’ and thus subject to shrinkage.
    alpha : float, default 0.6
        Blending weight between the raw normalised matrix and the diffused matrix.
        ``alpha=0`` → no diffusion, ``alpha=1`` → fully diffused.
    scale_genes : bool, default True
        If True, Z‑score the HVG matrix before graph construction (improves neighbour quality).
    gene_scaling : bool, default True
        If True, re‑scale each gene after diffusion so that its column‑sum matches the
        original total UMI count for that gene.
    verbose : bool, default False
        Print basic progress information.
    **kwargs : dict
        Ignored – present for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix with the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Load data – keep it dense for the maths that follows
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # raw counts
    if verbose:
        print("[magic_denoise] raw matrix:", X_arr.shape, "cells × genes")

    # ------------------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transform (Poisson) + library‑size normalisation
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)                       # √‑transform
    # Normalise each cell to sum = 1 (row‑stochastic √‑space)
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # Guard against cells with zero library size (should not happen in real data)
    libsize_sqrt[libsize_sqrt == 0] = 1.0

    if verbose:
        mean_sum = np.mean(np.sum(X_norm, axis=1))
        print(
            "[magic_denoise] after √ + lib‑size normalisation – mean row sum ≈",
            mean_sum,
        )

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (on the √‑space)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]   # matrix used for neighbour graph

    # ------------------------------------------------------------------
    # 4️⃣  Optional per‑gene Z‑scoring (improves Euclidean distances)
    # ------------------------------------------------------------------
    if scale_genes:
        gene_means = np.mean(X_graph, axis=0)
        gene_std = np.std(X_graph, axis=0)
        gene_std[gene_std == 0] = 1.0
        X_graph = (X_graph - gene_means) / gene_std

    # ------------------------------------------------------------------
    # 5️⃣  Build the k‑NN graph (graphtools uses a fast approximate Nystrom method)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised matrix (not only the HVGs)
    # ------------------------------------------------------------------
    diffused = _diffuse_data(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Blend the original normalised matrix and the diffused matrix
    # ------------------------------------------------------------------
    alpha = np.clip(alpha, 0.0, 1.0)
    blended = (1.0 - alpha) * X_norm + alpha * diffused

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform – multiply by **(libsize_sqrt)²** to restore count scale
    # ------------------------------------------------------------------
    # (√‑space)² → back to "counts" (up to a constant factor)
    denoised = np.square(blended)

    # Exact per‑cell library size (original total UMI count) = (libsize_sqrt)²
    libsize_counts = libsize_sqrt ** 2
    denoised = denoised * libsize_counts[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑wise re‑balancing (preserve original gene totals)
    # ------------------------------------------------------------------
    if gene_scaling:
        # Original gene sums (raw counts)
        orig_gene_sum = np.sum(X_arr, axis=0)
        # Denoised gene sums (before re‑scaling)
        den_gene_sum = np.sum(denoised, axis=0)

        # Avoid division by zero – genes with zero original sum stay unchanged
        safe = orig_gene_sum > 0
        scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        # Only re‑scale genes that were observed
        scale[safe] = orig_gene_sum[safe] / (den_gene_sum[safe] + np.finfo(np.float64).eps)

        denoised = denoised * scale[None, :]
        if verbose:
            avg_factor = np.mean(scale[safe]) if np.any(safe) else 1.0
            print(
                "[magic_denoise] gene‑wise scaling applied – mean factor ≈",
                f"{avg_factor:.3f}",
            )

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small positive entries
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(
                f"[magic_denoise] applying conditional shrinkage (beta={beta_shrink}, thresh={shrink_thresh})"
            )
        denoised = _shrink_small_values_conditional(denoised, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Numerical safety: clip negatives and tiny epsilons
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)
    eps = np.finfo(denoised.dtype).eps
    denoised[denoised < eps] = 0.0

    # ------------------------------------------------------------------
    # 🎯  Return a dense ndarray with the same shape as the input
    # ------------------------------------------------------------------
    return denoised
