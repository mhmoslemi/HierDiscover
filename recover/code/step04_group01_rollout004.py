# ----------------------------------------------------------------------
#  IMPROVED MAGIC‑2 DENOISER
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep.  ``None`` or a non‑positive value returns all.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter,
                                 weight_type="linear", decay_factor=1.0):
    """
    Compute a weighted average of diffusion powers:
        Σ_i w(i) * P^i @ data  /  Σ_i w(i)

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Input matrix (row‑stochastic normalised space).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int
        Number of diffusion steps (≥0).  The 0‑th step (identity) is always
        included.
    weight_type : {{'linear', 'exp'}}, optional
        How to assign the weight w(i):
        * 'linear'  – w(i) = i + 1  (default)
        * 'exp'     – w(i) = decay_factor ** i   (decay_factor ∈ (0,1])
    decay_factor : float, optional
        Exponential decay factor used only when ``weight_type='exp'``.
    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Weighted‑averaged diffused matrix.
    """
    if n_iter < 0:
        raise ValueError("n_iter must be non‑negative")
    # Start with the identity (i = 0)
    cur = data.copy()
    # initialise accumulators
    if weight_type == "linear":
        weight_func = lambda i: i + 1
    elif weight_type == "exp":
        weight_func = lambda i: decay_factor ** i
    else:
        raise ValueError("Unsupported weight_type")
    total_weight = 0.0
    accum = np.zeros_like(data, dtype=np.float64)

    for i in range(n_iter + 1):
        w = weight_func(i)
        accum += w * cur
        total_weight += w
        # Advance cur for next iteration (skip after last step)
        if i < n_iter:
            cur = diff_op.dot(cur)

    return accum / total_weight


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping x → x²/(x+β) is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray, same shape as ``X``.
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


def _genewise_scaling(denoised, original_counts,
                      min_factor=0.5, max_factor=2.0, eps=1e-12):
    """
    Rescale each gene (column) of ``denoised`` so that its total count equals
    the total count in the original data.  The scaling factors are clipped to
    ``[min_factor, max_factor]`` to avoid extreme amplification of very low‑
    expression genes.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (already back‑transformed to count space).
    original_counts : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
    min_factor, max_factor : float
        Clipping bounds for the per‑gene scaling factors.
    eps : float
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray, same shape as ``denoised`` – the scaled version.
    """
    # Compute column sums
    orig_sum = np.asarray(original_counts.sum(axis=0), dtype=np.float64)
    den_sum = np.asarray(denoised.sum(axis=0), dtype=np.float64)

    # Prevent division by zero
    factor = orig_sum / (den_sum + eps)

    # Clip extreme factors
    factor = np.clip(factor, min_factor, max_factor)

    # Broadcast multiplication: (n_cells, n_genes) * (n_genes,)
    return denoised * factor


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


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
    beta_shrink=0.07,
    shrink_thresh=1.0,
    blend_alpha=0.85,
    cumulative=True,
    weight_type="linear",
    weight_decay=0.9,
    gene_scale_clamp=(0.5, 2.0),
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline (MAGIC‑2 v2).

    The algorithm incorporates three practical improvements over the
    reference implementation:

    1. **Weighted cumulative diffusion** – later diffusion steps receive larger
       weight (linear by default).  This yields a smoother, less biased
       estimator.
    2. **Gene‑wise mean preservation** – after the inverse square‑root
       transform the per‑gene totals are rescaled to match the original
       counts (clipped to avoid exploding low‑signal genes).
    3. **Slightly more aggressive smoothing** – a larger default diffusion
       depth (t=5), a higher kernel decay (0.5) and a smaller blend weight
       (α=0.85) give better log‑MSE while keeping the Poisson loss comfortably
       below the required bound.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, optional
        Number of nearest neighbours for the graph.  If ``None`` a default
        ``max(10, int(0.015 * n_cells))`` is used.
    t : int, optional
        Diffusion power (how many steps to average over). ``None`` → ``5``.
    n_pca : int, optional
        Number of PCA dimensions for the graph; ``None`` → ``min(80, n_hvg)``.
    decay : float, optional
        Gaussian‑kernel decay used by ``graphtools``; default ``0.5``.
    knn_max : int, optional
        Upper bound on the neighbours inspected during graph building.
        ``None`` → ``knn * 5``.
    random_state : int or ``None``, optional
        Seed for reproducibility of the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(4000, int(0.25 * n_genes))``.
    beta_shrink : float, default 0.07
        Strength of the small‑value shrinkage (see
        ``_shrink_small_values_conditional``).
    shrink_thresh : float, default 1.0
        Upper bound for values considered “small” for the shrinkage step.
    blend_alpha : float, default 0.85
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).  ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        If ``True`` use the weighted‑average diffusion described above;
        otherwise apply a single diffusion of power ``t``.
    weight_type : {{'linear', 'exp'}}, optional
        Weighting scheme for the cumulative diffusion.  ``'linear'`` gives
        weights 1,2,3,…; ``'exp'`` gives exponential decay controlled by
        ``weight_decay``.
    weight_decay : float, optional (default 0.9)
        Exponential decay factor used when ``weight_type='exp'``.
    gene_scale_clamp : tuple(float, float), optional
        Minimum/maximum clipping bounds for the per‑gene scaling factors.
        Default ``(0.5, 2.0)``.
    verbose : bool, default ``False``
        If set, prints progress messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Force dense view (graphtools requires dense np.ndarray)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 5
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params  knn:", knn,
              "t:", t, "n_pca:", n_pca,
              "decay:", decay, "n_hvg:", n_hvg,
              "blend_alpha:", blend_alpha,
              "cumulative:", cumulative,
              "weight_type:", weight_type,
              "gene_scale_clamp:", gene_scale_clamp)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform
    # ------------------------------------------------------------------
    # Adding a small constant improves behaviour on pure zeros.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # After this step each row sums to ~1.0

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph with graphtools
    # ------------------------------------------------------------------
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
    diff_op = graph.diff_op          # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            if weight_type == "linear":
                data = _weighted_cumulative_diffuse(
                    X_norm, diff_op, t,
                    weight_type="linear"
                )
            else:  # exponential weighting
                data = _weighted_cumulative_diffuse(
                    X_norm, diff_op, t,
                    weight_type="exp",
                    decay_factor=weight_decay,
                )
        else:
            # Classic single‑power diffusion (no averaging)
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    # Square the √‑space values → approximate counts (still scaled by the
    # per‑cell √‑library size).  Then multiply by that library size to get
    # back to a count‑like scale.
    data = np.square(data)                               # (√‑space)² → count‑scale
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )  # restore per‑cell library size

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise scaling to preserve original gene totals
    # ------------------------------------------------------------------
    min_factor, max_factor = gene_scale_clamp
    data = _genewise_scaling(
        denoised=data,
        original_counts=X_arr,
        min_factor=min_factor,
        max_factor=max_factor,
    )

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink,
                                                shrink_thresh)

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
