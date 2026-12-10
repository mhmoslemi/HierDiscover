# ---------------------------------------------------------------
#  Improved MAGIC‑2 style denoiser with gene‑wise rescaling
# ---------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state


# -----------------------------------------------------------------
#  Helper utilities
# -----------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None``/non‑positive → all genes.

    Returns
    -------
    np.ndarray of int
        Indices of selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.7):
    """
    Compute a weighted sum of diffusion powers:

        (w0 I + w1 P + … + w_n Pⁿ) / Σ w_i   @   data

    with geometric weights w_i = weight_decay**i.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic data matrix (already library‑size normalised).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power that will be included.
    weight_decay : float in (0, 1]
        Decay factor for the geometric series.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Weighted‑cumulative diffusion of ``data``.
    """
    cur = data                      # P⁰ @ data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)      # Pⁱ @ data
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink very small positive entries while leaving larger ones unchanged.

    For 0 < x < ``thresh`` the mapping   x → x²/(x+β)   is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength (β > 0).
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray with the same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & ~small_mask

    out = np.zeros_like(X, dtype=np.float64)

    xs = X[small_mask]
    out[small_mask] = (xs * xs) / (xs + beta)

    out[large_mask] = X[large_mask]

    return out


def _symmetrize_transition(diff_op):
    """
    Make a row‑stochastic transition matrix symmetric
    (P ← (P + Pᵀ)/2) and renormalise rows.

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)

    Returns
    -------
    scipy.sparse.csr_matrix, row‑stochastic.
    """
    diff_op = diff_op.tocsr()
    sym = (diff_op + diff_op.T) * 0.5
    row_sums = np.asarray(sym.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv = sp.diags(1.0 / row_sums)
    return inv @ sym


# -----------------------------------------------------------------
#  Main denoising function
# -----------------------------------------------------------------

def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    beta_shrink=0.02,
    shrink_thresh=0.6,
    blend_alpha=0.92,
    cumulative=True,
    weight_decay=0.85,
    symmetrize=True,
    gene_rescaling=True,
    scale_cap=5.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑2 pipeline.

    The method follows the **reverse‑normalisation** order that keeps the
    Poisson loss low, and adds a lightweight *gene‑wise rescaling* step that
    aligns the per‑gene means of the denoised matrix with those of the raw
    data – a change that typically lowers the log‑normalised MSE without
    harming the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see original
        implementation – they control graph construction and diffusion.
    n_hvg : int, optional
        Number of highly‑variable genes for building the graph.
        Default ``min(4000, 0.25 * n_genes)``.
    beta_shrink, shrink_thresh : float, optional
        Parameters of the conditional shrinkage applied to very small values.
    blend_alpha : float in [0, 1], optional
        Weight of the diffused matrix when blended with the raw normalised
        matrix (α * diffused + (1‑α) * raw).  ``α = 1`` → no blending.
    cumulative : bool, default True
        Use weighted‑cumulative diffusion (`True`) or a single power (`False`).
    weight_decay : float in (0, 1], optional
        Geometric decay factor for the weighted cumulative diffusion.
    symmetrize : bool, default True
        Symmetrise the transition matrix before diffusion.
    gene_rescaling : bool, default True
        After diffusion in count space, rescale each gene so that its
        library‑size‑normalised mean matches the original mean.
    scale_cap : float, default 5.0
        Maximum absolute factor by which a gene may be up‑ or down‑scaled.
        Prevents pathological amplification for low‑expressed genes.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative float matrix – denoised “counts”.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # -----------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 array (the algorithm works in memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 6
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay,
              "symmetrize:", symmetrize,
              "gene_rescaling:", gene_rescaling)

    # -----------------------------------------------------------------
    # 1️⃣  Square‑root variance‑stabilising transform
    # -----------------------------------------------------------------
    # Adding 0.5 avoids a spike of exact zeros after sqrt.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # -----------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # -----------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # After this step each row sums to ≈1.

    # -----------------------------------------------------------------
    # 3️⃣  HVG selection (graph only)
    # -----------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes for graph")
    X_graph = X_norm[:, hvgs]

    # -----------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (graphtools)
    # -----------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic transition matrix (P)

    if symmetrize:
        diff_op = _symmetrize_transition(diff_op)

    # -----------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data
    # -----------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # -----------------------------------------------------------------
    # 6️⃣  Blend diffused matrix with raw normalised matrix
    # -----------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α={})".format(blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # -----------------------------------------------------------------
    # 7️⃣  Inverse √‑transform and restore original library magnitudes
    # -----------------------------------------------------------------
    data = np.square(data)                               # (√‑space)² → pseudo‑counts
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )                                                     # ∙ √(original libsize)

    # -----------------------------------------------------------------
    # 8️⃣  OPTIONAL: gene‑wise rescaling to preserve original gene means
    # -----------------------------------------------------------------
    if gene_rescaling:
        # Library‑size normalise both matrices (row‑sum = 1)
        orig_libnorm = scprep.normalize.library_size_normalize(
            X_arr, rescale=1.0
        )
        denoised_libnorm = scprep.normalize.library_size_normalize(
            data, rescale=1.0
        )
        # Per‑gene means
        gene_means_orig = orig_libnorm.mean(axis=0)
        gene_means_den = denoised_libnorm.mean(axis=0)

        # Compute safe scaling factors
        eps = 1e-12
        scaling = np.ones_like(gene_means_orig, dtype=np.float64)
        mask = gene_means_den > eps
        scaling[mask] = gene_means_orig[mask] / gene_means_den[mask]

        # Cap extreme factors (helps stability & Poisson loss)
        scaling = np.clip(scaling, 1.0 / scale_cap, scale_cap)

        # Apply column‑wise scaling
        data = data * scaling[None, :]

        if verbose:
            print("[magic_denoise] gene‑wise rescaling applied (cap={})".format(scale_cap))

    # -----------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # -----------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] small‑value shrinkage (β={}, thresh={})"
                  .format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(
            data, beta_shrink, shrink_thresh
        )

    # -----------------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity
    # -----------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # -----------------------------------------------------------------
    # 🔚  Return dense ndarray matching the input shape
    # -----------------------------------------------------------------
    return data
