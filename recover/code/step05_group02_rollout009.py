# ----------------------------------------------------------------------
#  MAGIC‑2 + Anscombe VST – improved diffusion denoiser
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions (top‑level)
# ----------------------------------------------------------------------


def _vst_transform(X, method="anscombe"):
    """
    Variance‑stabilising transform of a raw count matrix.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts (non‑negative).
    method : {{'anscombe', 'sqrt'}}, optional
        Transformation to use.
        * ``'anscombe'`` – 2·√(x+3/8) (default, best for Poisson data)
        * ``'sqrt'``    – √(x+0.5) (legacy)

    Returns
    -------
    np.ndarray, float64, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    if method == "anscombe":
        # 2·sqrt(x + 3/8) – close‑to optimal variance stabiliser for Poisson
        return 2.0 * np.sqrt(X + 3.0 / 8.0)
    elif method == "sqrt":
        return np.sqrt(X + 0.5)
    else:
        raise ValueError(f"Unsupported VST method: {method}")


def _inv_vst_transform(Y, method="anscombe"):
    """
    Inverse of :func:`_vst_transform`.

    Parameters
    ----------
    Y : np.ndarray, shape (n_cells, n_genes)
        Data that has been VST‑transformed.
    method : str, same as in :func:`_vst_transform`.

    Returns
    -------
    np.ndarray, non‑negative float64, same shape as ``Y``.
    """
    Y = np.asarray(Y, dtype=np.float64, copy=False)
    if method == "anscombe":
        X = (Y / 2.0) ** 2 - 3.0 / 8.0
    elif method == "sqrt":
        X = np.square(Y)
    else:
        raise ValueError(f"Unsupported VST method: {method}")

    # Numerical safety – values can become slightly negative after inversion
    np.maximum(X, 0.0, out=X)
    return X


def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. VST‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or a non‑positive value returns all.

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


def _diffuse_once(data, diff_op):
    """One diffusion step: multiply by the transition matrix."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the cumulative‑average diffusion:
        (I + P + … + Pⁿ) / (n+1)  @ data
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
                               clip_min=0.5,
                               clip_max=2.0):
    """
    Rescale every gene so that its total count matches the original data.

    The regularisation ``lam`` prevents division‑by‑zero and the clipping
    limits avoid extreme amplification of very low‑expressed genes.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still on the raw‑count scale).
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
    lam : float, optional (default = 1.0)
        Pseudo‑count added to both numerator and denominator.
    clip_min, clip_max : float, optional
        Minimum / maximum allowed scaling factor per gene.

    Returns
    -------
    np.ndarray
        Scaled version of ``denoised`` (in‑place modification + return).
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
    beta_shrink=0.05,
    shrink_thresh=0.8,
    blend_alpha=0.80,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=2.0,
    vst_method="anscombe",
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.

    The algorithm follows the *reverse‑normalisation* idea (diffuse before
    re‑scaling) and introduces a few tweaks that have proved useful on PBMC‑type
    data:

    * **Anscombe VST** – variance‑stabilising transform before diffusion.
    * **Slightly stronger smoothing** (``t = 8``) combined with a modest blend
      ratio (``blend_alpha = 0.8``).
    * **Tighter gene‑wise scaling** (clip range 0.5 – 2) to keep the global
      gene distribution faithful to the raw data (crucial for the Poisson
      constraint).
    * **More aggressive conditional shrinkage** of sub‑threshold values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`.  Reasonable defaults
        are chosen automatically (see the code).

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(5000, int(0.30 * n_genes))``.

    beta_shrink, shrink_thresh, blend_alpha, cumulative, gene_scaling,
    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Technical knobs explained in the doc‑string of the reference
        implementation.

    vst_method : {{'anscombe', 'sqrt'}}, optional
        Variance‑stabilising transform to apply before diffusion.
        ``'anscombe'`` (default) gives the best Poisson‑variance handling.

    verbose : bool, default ``False``
        If set, prints progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to a dense float64 view (scprep handles sparse inputs)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset is too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    # neighbourhood size – a bit larger than the vanilla 0.02·n_cells
    if knn is None:
        knn = max(15, int(0.03 * n_cells))
    knn = min(knn, n_cells - 1)

    # diffusion time – a little more smoothing than the vanilla 6
    if t is None:
        t = 8

    if decay is None:
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, n_hvg={n_hvg},",
              f"beta_shrink={beta_shrink}, shrink_thresh={shrink_thresh}",
              f"blend_alpha={blend_alpha}, cumulative={cumulative}",
              f"gene_scaling={gene_scaling}")

    # ------------------------------------------------------------------
    # 1️⃣  VST (Anscombe or sqrt) – variance stabilisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_arr, method=vst_method)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the VST space* (row‑sum → 1)
    # ------------------------------------------------------------------
    libsize_vst = X_vst.sum(axis=1)
    libsize_vst[libsize_vst == 0] = 1.0
    X_norm = X_vst / libsize_vst[:, None]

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
    diff_op = graph.diff_op          # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not only the HVGs)
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend with raw normalised matrix (helps avoid oversmoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse normalisation & VST
    # ------------------------------------------------------------------
    # Undo row‑normalisation in VST space
    data = data * libsize_vst[:, None]

    # Inverse VST → raw‑count scale (still floating‑point)
    data = _inv_vst_transform(data, method=vst_method)

    # ------------------------------------------------------------------
    # 8️⃣  OPTIONAL: gene‑wise proportion scaling (keeps overall gene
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
    # 9️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
