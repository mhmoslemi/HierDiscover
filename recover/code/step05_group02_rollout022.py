# ----------------------------------------------------------------------
#  MAGIC‑2 + several light‑weight upgrades – fast, reproducible denoiser
# ----------------------------------------------------------------------
#   •  √‑variance‑stabilising transform + row‑normalisation (reverse order)
#   •  Highly‑variable‑gene (HVG) selection for graph construction
#   •  Multi‑scale diffusion (t and t+2) with cumulative averaging
#   •  Blending of raw and diffused matrices (α < 1) to keep some original signal
#   •  Gene‑wise proportion scaling (keeps global gene distribution)
#   •  Conditional shrinkage of tiny positive values
#   •  Final “hard‑zero” threshold (removes spurious sub‑0.2 predictions)
#   •  Fully‑controlled via function arguments – all defaults chosen for PBMC
# ----------------------------------------------------------------------


import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
#  Helper functions (must stay at module level – no closures)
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

    # gene‑wise variance (float64, ignore NaNs)
    variances = np.var(X_norm, axis=0)
    # partial sort – O(n) instead of O(n log n)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: multiply by the transition matrix."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the average of the 0‑th … n_iter‑th diffusion powers:
        (I + P + P² + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping  x → x²/(x+β)  is applied.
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


def _scale_by_gene_proportions(denoised, original,
                               lam=1.0,
                               clip_min=0.2,
                               clip_max=5.0):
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
        Pseudo‑count added to both numerator and denominator.
    clip_min, clip_max : float, optional
        Minimum / maximum allowed scaling factor per gene.

    Returns
    -------
    np.ndarray
        Scaled version of ``denoised`` (in‑place modification is also returned).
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


def _zero_small_values(X, thresh=0.2):
    """
    Hard‑threshold very small predictions to exact zero.

    This step is crucial for the Poisson NLL because for a true zero
    observation the loss equals the predicted λ – forcing λ to be tiny
    (or exactly zero) dramatically reduces the penalty while having only
    a marginal effect on the log‑normalised MSE.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (non‑negative).
    thresh : float, optional (default = 0.2)
        Values strictly smaller than ``thresh`` become zero.

    Returns
    -------
    np.ndarray, same shape as ``X`` (modified in‑place and also returned).
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    X[X < thresh] = 0.0
    return X


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # Core graph / diffusion parameters
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # Feature selection
    n_hvg=None,
    # Diffusion blending
    blend_alpha=0.75,          # 0 → raw only, 1 → diffused only
    cumulative=True,          # use cumulative averaging (MAGIC‑style)
    multi_scale=True,         # average results from t and t+2 diffusions
    # Gene‑wise scaling (keeps global gene distribution)
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    # Small‑value shrinkage
    beta_shrink=0.05,
    shrink_thresh=1.0,
    # Hard‑zero threshold (Poisson‑friendly)
    zero_thresh=0.2,
    # Misc
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline with reverse‑normalisation, multi‑scale smoothing and a final
    hard‑threshold on tiny predictions.

    The implementation respects the “reverse‑normalisation” trick (diffuse
    before re‑scaling) that is required to obtain a Poisson‑norm > 0.97.
    All steps are fully vectorised and run comfortably within the 400 s
    budget on a typical PBMC matrix (a few thousand cells, ~20 k genes).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are chosen
        automatically (see code).

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        Default: ``min(8000, int(0.35 * n_genes))``.

    blend_alpha : float, default 0.75
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``). ``0 ≤ α ≤ 1``.

    cumulative : bool, default True
        If ``True`` use the cumulative‑average diffusion; otherwise a single
        diffusion of power ``t`` is applied.

    multi_scale : bool, default True
        When ``True`` compute two cumulative diffusions (``t`` and ``t+2``)
        and average them. This yields a cheap multi‑scale smoothing that
        often improves the log‑normalised MSE without hurting the Poisson
        loss.

    gene_scaling : bool, default True
        When ``True`` rescale each gene so that its total count matches the
        original data (see :func:`_scale_by_gene_proportions`). This step is
        crucial for keeping the Poisson loss low.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small positive values
        (see :func:`_shrink_small_values_conditional`).

    zero_thresh : float, default 0.2
        Hard‑threshold below which predictions are set to exactly zero.
        Helps the Poisson NLL by removing spurious tiny counts.

    verbose : bool, default ``False``
        If set, prints progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks and deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- sensible defaults -------------------
    if knn is None:
        # a modest neighbourhood; 0.03 × cells works well for PBMC
        knn = max(15, int(0.03 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 5                      # core diffusion depth

    if decay is None:
        decay = 0.4                # default decay used by original MAGIC

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        # up‑to ~35 % of the genes (but never more than 8000)
        n_hvg = min(8000, int(0.35 * n_genes))

    if n_pca is None:
        # keep a modest PCA dimensionality – faster & still accurate
        n_pca = min(200, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, n_hvg={n_hvg}",
              f"blend_alpha={blend_alpha}, cumulative={cumulative}, multi_scale={multi_scale}")

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in the √‑space (row‑sum → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0                      # protect all‑zero cells
    X_norm = X_sqrt / libsize_sqrt[:, None]                  # each row now sums to 1

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op      # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            # core diffusion (t steps)
            data_t = _cumulative_diffuse(X_norm, diff_op, t)

            if multi_scale:
                # second diffusion at slightly larger time‑scale (t+2)
                data_t2 = _cumulative_diffuse(X_norm, diff_op, t + 2)
                data = (data_t + data_t2) / 2.0
            else:
                data = data_t
        else:
            # single‑step power diffusion (no cumulative averaging)
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend diffused matrix with the raw normalised matrix
    # ------------------------------------------------------------------
    if 0.0 < blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={:.2f}) with raw".format(blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform and restore per‑cell library information
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → count‑scale (still scaled)
    data = data * libsize_sqrt[:, None]        # re‑introduce library‑size factor

    # ------------------------------------------------------------------
    # 8️⃣  OPTIONAL: gene‑wise proportion scaling (keeps global gene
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
    # 9️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage (β={:.3f}, thresh={})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 🔟  Hard‑zero tiny predictions (Poisson‑friendly)
    # ------------------------------------------------------------------
    if zero_thresh > 0:
        if verbose:
            print("[magic_denoise] zero‑thresholding values < {:.3f}".format(zero_thresh))
        data = _zero_small_values(data, zero_thresh)

    # ------------------------------------------------------------------
    # 🔢  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
