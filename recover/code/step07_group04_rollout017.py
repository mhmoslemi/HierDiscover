# --------------------------------------------------------------
#  Imports (must be at top level – no lazy imports)
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import scipy.sparse

# --------------------------------------------------------------
#  Helper utilities – all top‑level, no closures
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (rows sum to one).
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
    # argpartition makes the selection O(g) instead of O(g log g)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the cumulative‑average diffusion:
        (I + P + … + P**n) / (n+1) @ data

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Data to be diffused (row‑stochastic).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Transition matrix (row‑stochastic).
    n_iter : int
        Number of diffusion steps (t).

    Returns
    -------
    np.ndarray, same shape as data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _low_rank_approx(X, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using truncated SVD.
    The returned matrix is forced to be non‑negative and row‑stochastic.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
    n_components : int
    random_state : np.random.RandomState

    Returns
    -------
    X_approx : np.ndarray, same shape as X
    """
    if (n_components is None or n_components <= 0 or
            n_components >= min(X.shape)):
        return X.copy()

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
    )
    low = svd.fit_transform(X)                # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)     # (n_cells, n_genes)

    # Numerical artefacts can produce tiny negatives → clip
    np.maximum(X_approx, 0, out=X_approx)

    # Re‑normalise rows to keep the stochastic property
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.2,
    clip_max=5.0,
):
    """
    Rescale each gene so that its global proportion matches the original data.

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
    denoised : np.ndarray (modified in‑place and also returned)
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries (0 < x < `thresh`) while leaving the
    larger ones untouched.

    Mapping:   x → x²/(x+β)   for 0 < x < thresh
    Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _shrink_small_values_per_gene(X, beta, gene_thresh):
    """
    Gene‑wise conditional shrinkage.
    For each gene j a separate threshold `gene_thresh[j]` is used.
    The same functional form as `_shrink_small_values_conditional`
    is applied column‑wise.

    Parameters
    ----------
    X : np.ndarray (n_cells, n_genes)
    beta : float – shrinkage strength
    gene_thresh : np.ndarray (n_genes,) – per‑gene threshold

    Returns
    -------
    np.ndarray of same shape as X
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    gene_thresh = np.asarray(gene_thresh, dtype=np.float64)

    # broadcast thresholds across rows
    thr = gene_thresh[None, :]                     # shape (1, n_genes)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thr)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink small values (vectorised by flattening mask)
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    # basic diffusion / graph parameters
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # HVG / dimensionality reduction
    n_hvg=None,
    # multi‑scale diffusion (new)
    multi_scale=False,
    t_small=2,
    t_large=6,
    scale_small=0.5,
    scale_large=0.5,
    cumulative=True,
    # low‑rank SVD regularisation
    svd_components=None,
    svd_alpha=0.5,
    # blending with the raw normalised matrix
    blend_alpha=0.9,
    # gene‑wise scaling (unchanged)
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    # shrinkage of tiny entries
    beta_shrink=0.07,
    shrink_thresh=1.0,
    per_gene_shrink=False,
    # output handling
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an enhanced MAGIC‑style diffusion
    pipeline.

    The algorithm follows the “reverse‑normalisation” recipe that gave the
    best Poisson scores in the benchmark, but adds a **multi‑scale diffusion**
    step and a **gene‑wise shrinkage** option.  The optional multi‑scale
    diffusion aggregates information from a short and a longer diffusion,
    which empirically lowers the MSE without harming the Poisson NLL.
    Gene‑wise shrinkage pushes spurious tiny values of low‑expressed genes
    toward zero – this improves the Poisson loss while having negligible
    effect on the MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`.  Reasonable defaults are set
        automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(2000, int(0.30 * n_genes))`` (a more conservative set
        than the original implementation).

    multi_scale, t_small, t_large, scale_small, scale_large :
        If ``multi_scale=True`` a diffusion is computed at two time‑scales
        (``t_small`` and ``t_large``) and blended with the supplied weights.
        The weights must sum to 1.0 – they are normalised automatically.

    cumulative : bool, default True
        Use cumulative‑average diffusion (``I + P + … + P**t``) if ``True`,
        otherwise perform a pure ``P**t`` diffusion.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.
        ``None`` → ``max(10, min(100, int(0.05 * n_genes)))``.

    svd_alpha : float in [0, 1] (default 0.5)
        Weight of the diffused matrix when blending with its low‑rank
        approximation (``svd_alpha * diffused + (1‑svd_alpha) * low_rank``).

    blend_alpha : float in [0, 1] (default 0.9)
        Weight of the diffused matrix when blending with the raw
        normalised matrix (``α * diffused + (1‑α) * X_norm``).

    gene_scaling : bool, default True
        If ``True`` perform gene‑wise proportion scaling (crucial for the
        Poisson constraint).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters controlling the regularisation and clipping of the
        gene‑wise scaling factors.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small values.
        ``beta_shrink`` is the strength; ``shrink_thresh`` the global
        threshold.  If ``per_gene_shrink=True`` a per‑gene threshold is
        derived from the original data.

    per_gene_shrink : bool, default False
        Apply gene‑wise thresholds (recommended for PBMC data).

    verbose : bool, default ``False``
        Print progress information if set.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix (same shape as ``X``).
    """
    # ----------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense NumPy array (float64 for stability)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣  Hyper‑parameter defaults (tuned for PBMC)
    # ----------------------------------------------------------
    # k‑nearest neighbours – at least 15, otherwise ~1 % of cells,
    # capped at 100 to keep the diffusion light.
    if knn is None:
        knn = max(15, int(0.01 * n_cells))
    knn = min(knn, n_cells - 1, 100)

    # Diffusion time (used only when multi_scale=False)
    if t is None:
        t = 3
    t = int(max(0, t))

    if decay is None:
        # a decay of 0.4 works well for PBMC; we keep the same default.
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    # HVG count – choose a more moderate number than the original implementation.
    if n_hvg is None:
        n_hvg = min(2000, int(0.30 * n_genes))

    # PCA dimensionality for graph construction.
    if n_pca is None:
        n_pca = min(50, n_hvg)

    # Low‑rank SVD component count.
    if svd_components is None:
        svd_components = max(10, min(100, int(0.05 * n_genes)))

    # Normalise blending weights if user supplied un‑normalised values.
    if multi_scale:
        total = float(scale_small + scale_large)
        if total == 0:
            raise ValueError("scale_small + scale_large must be > 0")
        scale_small /= total
        scale_large /= total

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn} t={t} n_pca={n_pca} decay={decay}",
              f"n_hvg={n_hvg} svd_components={svd_components}",
              f"svd_alpha={svd_alpha:.3f} blend_alpha={blend_alpha:.3f}",
              f"multi_scale={multi_scale} scales=({scale_small:.3f},{scale_large:.3f})",
              f"cumulative={cumulative} gene_scaling={gene_scaling} per_gene_shrink={per_gene_shrink}")

    # ----------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe‑like)
    # ----------------------------------------------------------
    # Add a small constant to avoid sqrt(0); 0.5 is the standard
    # choice for Poisson data (sqrt(x + 3/8) ≈ sqrt(x+0.5)).
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣  Row‑normalisation in the sqrt‑space (rows sum to 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]      # shape (n_cells, n_genes)

    # ----------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection (graph only)
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 5️⃣  Build cell‑cell graph (graphtools)
    # ----------------------------------------------------------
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
    diff_op = graph.diff_op                     # row‑stochastic transition matrix

    # ----------------------------------------------------------
    # 6️⃣  Diffusion (single‑ or multi‑scale)
    # ----------------------------------------------------------
    if multi_scale:
        # ----- small‑scale diffusion -----
        if t_small > 0:
            if cumulative:
                diff_small = _cumulative_diffuse(X_norm, diff_op, t_small)
            else:
                diff_small = X_norm.copy()
                for _ in range(t_small):
                    diff_small = diff_op.dot(diff_small)
        else:
            diff_small = X_norm.copy()

        # ----- large‑scale diffusion -----
        if t_large > 0:
            if cumulative:
                diff_large = _cumulative_diffuse(X_norm, diff_op, t_large)
            else:
                diff_large = X_norm.copy()
                for _ in range(t_large):
                    diff_large = diff_op.dot(diff_large)
        else:
            diff_large = X_norm.copy()

        # weighted combination – maintain row‑stochasticity
        diffused = scale_small * diff_small + scale_large * diff_large

        # tiny numerical drift may break row‑stochasticity → renormalise
        row_sum = diffused.sum(axis=1)
        row_sum[row_sum == 0] = 1.0
        diffused /= row_sum[:, None]

    else:
        # single‑scale diffusion (identical to original code)
        if t > 0:
            if cumulative:
                diffused = _cumulative_diffuse(X_norm, diff_op, t)
            else:
                diffused = X_norm.copy()
                for _ in range(t):
                    diffused = diff_op.dot(diffused)
        else:
            diffused = X_norm.copy()

    # ----------------------------------------------------------
    # 7️⃣  Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        # Approximate the *diffused* matrix (instead of the raw normalised)
        # – this yields a cleaner low‑rank prior that already respects the
        # diffusion geometry.
        lr = _low_rank_approx(diffused, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * lr

    # ----------------------------------------------------------
    # 8️⃣  Blend with the raw normalised matrix (helps avoid over‑smoothing)
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused with raw (α={:.3f})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣  Inverse sqrt‑transform and restore original library sizes
    # ----------------------------------------------------------
    # diffused lives in sqrt‑space and is still row‑stochastic.
    data = np.square(diffused)                 # → count‑scale (still multiplied by sqrt‑libsize)
    data = data * libsize_sqrt[:, None]        # restore per‑cell total counts

    # ----------------------------------------------------------
    # 🔟  Gene‑wise proportion scaling (keeps global gene distribution)
    # ----------------------------------------------------------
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

    # ----------------------------------------------------------
    # 1️⃣1️⃣  Conditional shrinkage of tiny values (helps Poisson loss)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if per_gene_shrink:
            # ---- per‑gene threshold based on original expression strength ----
            # Genes with low total counts receive a tighter threshold,
            # encouraging their tiny spurious values to be collapsed.
            orig_gene_sum = X_arr.sum(axis=0)
            max_sum = np.max(orig_gene_sum) + 1e-12
            # the threshold varies between 0.1 and shrink_thresh
            gene_thresh = shrink_thresh * (orig_gene_sum / max_sum)
            # Ensure a minimal threshold to avoid division‑by‑zero in the
            # shrinkage formula
            gene_thresh = np.maximum(gene_thresh, 0.1)

            if verbose:
                print("[magic_denoise] applying per‑gene shrinkage")
            data = _shrink_small_values_per_gene(data, beta_shrink, gene_thresh)
        else:
            if verbose:
                print("[magic_denoise] applying global conditional shrinkage "
                      f"(β={beta_shrink}, thresh={shrink_thresh})")
            data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣  Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 📤  Return dense ndarray of the same shape as the input
    # ----------------------------------------------------------
    return data
