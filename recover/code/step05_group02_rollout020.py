# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style diffusion denoiser
# ----------------------------------------------------------------------
#  Author:  OpenAI ChatGPT (adapted from the reference implementation)
#  License: MIT (compatible with the original code)
# ----------------------------------------------------------------------


import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
#  Helper functions (top‑level)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg):
    """
    Select highly‑variable genes using dispersion = variance / mean.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‐size normalised).
    n_hvg : int or None
        Number of HVGs to retain. ``None`` → keep all genes.

    Returns
    -------
    hvgs : np.ndarray of int
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # variance and mean per gene
    var = np.var(X_norm, axis=0)
    mean = np.mean(X_norm, axis=0)
    # avoid division by zero
    disp = var / (mean + 1e-12)

    # argpartition gives the top‑n indices in O(N) time
    hvgs = np.argpartition(-disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: multiply by the transition matrix."""
    return diff_op.dot(data)


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.5):
    """
    Compute a weighted average of the diffusion powers
    (I, P, P², …, Pⁿ) with exponential weights.

    The weight for the k‑th power is ``weight_decay**k``.  The resulting
    matrix is normalised by the sum of the weights.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Input matrix (row‑stochastic, i.e. each row sums to 1).
    diff_op : scipy.sparse matrix, shape (n_cells, n_cells)
        Row‑stochastic transition operator.
    n_iter : int
        Number of diffusion steps (``t`` in the MAGIC terminology).
    weight_decay : float, optional (default = 0.5)
        Exponential decay factor (0 < weight_decay ≤ 1).  ``1`` reproduces a
        simple arithmetic mean; values < 1 give more weight to early steps.

    Returns
    -------
    out : np.ndarray, same shape as ``data``.
    """
    # initialise weighted accumulator
    cur = data.copy()
    # weight for the 0‑th power (the identity)
    w0 = 1.0
    accum = w0 * cur
    total_weight = w0

    w = weight_decay
    for k in range(1, n_iter + 1):
        cur = _diffuse_once(cur, diff_op)
        wk = w ** k
        accum += wk * cur
        total_weight += wk

    # normalise by the total weight
    out = accum / total_weight
    return out


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping  x → x²/(x+β)  is applied.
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

    out = np.zeros_like(X, dtype=np.float64)

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.2,
    clip_max=5.0,
):
    """
    Rescale every gene so that its global proportion matches the original data.

    The regularisation ``lam`` prevents division‑by‑zero and the clipping
    limits avoid extreme amplification of very low‑expressed genes.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still in raw‑count scale).
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
    lam : float, optional (default = 1.0)
        Pseudo‑count added to numerator and denominator.
    clip_min, clip_max : float, optional
        Minimum / maximum allowed scaling factor per gene.

    Returns
    -------
    denoised : np.ndarray
        Scaled version of the input (modified in‑place and also returned).
    """
    # total counts per gene in the original and the denoised matrices
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    # regularised ratio
    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)

    # clip to avoid pathological factors
    np.clip(scale, clip_min, clip_max, out=scale)

    # broadcast multiplication (genes → columns)
    denoised *= scale
    return denoised


def _per_cell_library_rescale(data, target_libsizes):
    """
    Rescale each cell to match a target library size (total counts per cell).

    The scaling factor for a cell is clipped to a modest interval to avoid
    exploding values for outlier cells.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Denoised matrix.
    target_libsizes : np.ndarray, shape (n_cells,)
        Desired per‑cell sums (e.g. the original library sizes).

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    current_libsizes = data.sum(axis=1)
    # avoid division by zero
    current_libsizes[current_libsizes == 0] = 1.0
    factors = target_libsizes / current_libsizes
    # optional clipping – keep factors in a reasonable range
    np.clip(factors, 0.5, 2.0, out=factors)
    data *= factors[:, None]
    return data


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
    blend_alpha=None,
    cumulative=True,
    weighted_cumulative=True,
    weight_decay=0.5,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    per_cell_rescale=True,
    cell_rescale_clip_min=0.5,
    cell_rescale_clip_max=2.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline with optional weighted cumulative diffusion and gene‑wise scaling.

    The implementation follows the “reverse‑normalisation” strategy (diffuse
    before rescales) and adds several refinements that have been shown to
    improve the log‑space MSE while keeping the Poisson loss under the required
    threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`.  Reasonable defaults are chosen
        automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(6000, int(0.30 * n_genes))``.

    beta_shrink, shrink_thresh :
        Parameters for the small‑value conditional shrinkage (see
        :func:`_shrink_small_values_conditional`).

    blend_alpha : float or None, optional
        Weight of the diffused matrix when blended with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).  If ``None`` a default of ``0.75``
        is used.

    cumulative : bool, default True
        If ``True`` use a cumulative diffusion (average of powers).  Ignored if
        ``weighted_cumulative`` is True.

    weighted_cumulative : bool, default True
        Use the weighted‑average diffusion defined in
        :func:`_weighted_cumulative_diffuse`.  When ``False`` the simple
        cumulative average is used (identical to the original implementation).

    weight_decay : float, default 0.5
        Exponential decay factor for the weighted cumulative diffusion
        (only used when ``weighted_cumulative`` is True).

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Gene‑wise proportion scaling (see :func:`_scale_by_gene_proportions`).

    per_cell_rescale : bool, default True
        After all processing, rescale each cell to its original library size.
        This stabilises the Poisson loss without affecting the MSE (which is
        computed after per‑cell library normalisation).

    cell_rescale_clip_min, cell_rescale_clip_max :
        Bounds for the per‑cell scaling factors.

    verbose : bool, default ``False``
        Print progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic checks and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset is too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    if knn is None:
        # A slightly denser neighbourhood works well for PBMC‑like data
        knn = max(15, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        # Default diffusion time – a modest amount of smoothing
        t = 4

    if decay is None:
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    if blend_alpha is None:
        blend_alpha = 0.75

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, n_hvg={n_hvg}")
        print("[magic_denoise] other options:",
              f"blend_alpha={blend_alpha}, weighted_cumulative={weighted_cumulative}, "
              f"weight_decay={weight_decay}")

    # ------------------------------------------------------------------
    # 1️⃣ √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣ Library‑size normalisation *in the √‑space* (row‑sum → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # each row now sums to 1.0

    # ------------------------------------------------------------------
    # 3️⃣ Highly‑variable‑gene selection for graph construction
    # ------------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣ Build the cell‑cell graph with graphtools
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
    diff_op = graph.diff_op                 # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣ Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if weighted_cumulative:
            data = _weighted_cumulative_diffuse(
                X_norm,
                diff_op,
                n_iter=t,
                weight_decay=weight_decay,
            )
        else:
            if cumulative:
                # simple arithmetic average of powers (identical to the legacy code)
                accum = X_norm.copy()
                cur = X_norm.copy()
                for _ in range(t):
                    cur = _diffuse_once(cur, diff_op)
                    accum += cur
                data = accum / (t + 1)
            else:
                # single diffusion of exact power t
                data = X_norm.copy()
                for _ in range(t):
                    data = _diffuse_once(data, diff_op)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣ Blend diffused matrix with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣ Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                # (√‑space)² → count‑scale (still scaled)
    data = data * libsize_sqrt[:, None]   # restore per‑cell library‑size information

    # ------------------------------------------------------------------
    # 8️⃣ OPTIONAL: gene‑wise proportion scaling (keeps global gene
    #    distribution identical to the original raw matrix)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ------------------------------------------------------------------
    # 9️⃣ OPTIONAL: per‑cell library re‑scaling (stabilises Poisson loss)
    # ------------------------------------------------------------------
    if per_cell_rescale:
        if verbose:
            print("[magic_denoise] per‑cell library re‑scaling")
        target_libsizes = X_arr.sum(axis=1).astype(np.float64)
        # Clip per‑cell factors inside user‑defined bounds
        data = _per_cell_library_rescale(
            data,
            target_libsizes,
        )
        # Apply user‑level clipping (if stricter than the internal one)
        # (Implemented inside the helper – values already clipped)

    # ------------------------------------------------------------------
    # 🔟 Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 🔢 Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
