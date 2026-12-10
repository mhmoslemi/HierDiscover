# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from scipy.sparse.linalg import eigs

# ----------------------------------------------------------------------
#  Helper functions (all top‑level)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins=20, min_mean=1e-3):
    """
    Dispersion‑based HVG selection (a light Seurat‑like implementation).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (e.g. √‑space, library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or a non‑positive value → all genes.
    n_bins : int, optional (default = 20)
        Number of mean‑expression bins used for dispersion normalisation.
    min_mean : float, optional (default = 1e‑3)
        Genes with a mean below this are discarded from the HVG list.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # mean & variance per gene
    gene_means = X_norm.mean(axis=0)
    gene_vars = X_norm.var(axis=0)

    # raw dispersion (variance/mean)
    disp = gene_vars / (gene_means + 1e-12)

    # bin genes by mean expression
    quantiles = np.quantile(gene_means, np.linspace(0, 1, n_bins + 1))
    # ensure unique bin edges
    quantiles[0] -= 1e-12
    bin_idx = np.digitize(gene_means, quantiles) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    # compute z‑score of dispersion within each bin
    disp_z = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        disp_bin = disp[mask]
        med = np.median(disp_bin)
        mad = np.median(np.abs(disp_bin - med)) + 1e-12
        disp_z[mask] = (disp_bin - med) / mad

    # penalise genes with very low mean expression
    disp_z[gene_means < min_mean] = -np.inf

    # pick top‑n_hvg genes
    hvgs = np.argpartition(-disp_z, n_hvg - 1)[:n_hvg]
    return hvgs


def _estimate_diffusion_t(diff_op, target_decay=0.5, max_t=10):
    """
    Estimate a diffusion time ``t`` such that the second eigenvalue ``λ2`` of the
    transition matrix raised to ``t`` is approximately ``target_decay``.
    If the eigenvalue cannot be estimated, ``None`` is returned.

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    target_decay : float, optional (default = 0.5)
        Desired attenuation of the second eigen‑mode.
    max_t : int, optional (default = 10)
        Upper bound for the returned ``t``.

    Returns
    -------
    t_est : int or None
    """
    try:
        # Compute the two largest‑magnitude eigenvalues (λ1≈1, λ2)
        vals, _ = eigs(diff_op.T, k=2, which="LM", maxiter=2000, tol=1e-4)
        vals = np.real(vals)
        # sort descending by absolute value
        vals = np.sort(np.abs(vals))[::-1]
        if len(vals) < 2:
            return None
        lam2 = vals[1]
        if lam2 <= 0 or lam2 >= 1:
            return None
        # t such that lam2**t ≈ target_decay  →  t = log(target)/log(lam2)
        t_est = np.log(target_decay) / np.log(lam2)
        t_int = max(1, int(round(t_est)))
        return min(t_int, max_t)
    except Exception:
        return None


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.5):
    """
    Weighted average of diffusion powers:
        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data
    where w_i = weight_decay**i (geometric weighting, w0 = 1).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic (already normalised) data to be diffused.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Geometric decay factor.

    Returns
    -------
    result : np.ndarray, shape (n_cells, n_features)
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """
    Compress very small positive entries while leaving larger ones untouched.
    Mapping for 0 < x < `thresh` :
        x → x² / (x + β)
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 0.5)

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values unchanged
    out[large_mask] = X[large_mask]

    return out


def _lowrank_approximation(X, n_components, random_state=None):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using randomized SVD.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    n_components : int
        Number of singular vectors to retain.  Must be > 0.
    random_state : int or RandomState, optional
        Seed for reproducibility.

    Returns
    -------
    X_lowrank : np.ndarray, shape (n_cells, n_genes)
        Re‑constructed matrix with negative entries set to 0 and rows again
        normalised to sum to 1.
    """
    if n_components is None or n_components <= 0:
        return X

    n_cells, n_genes = X.shape
    n_components = int(min(n_components, n_cells - 1, n_genes - 1))
    if n_components <= 0:
        return X

    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        n_iter=5,
        random_state=random_state,
    )
    transformed = svd.fit_transform(X)
    X_recon = svd.inverse_transform(transformed)

    # Clip negative values – they cannot be interpreted as expression
    np.maximum(X_recon, 0, out=X_recon)

    # Row‑normalise again (row‑stochastic)
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _scale_genes_to_original(data, orig_gene_sums, clip_min=0.3, clip_max=3.0):
    """
    Rescale each gene (column) so that its total count matches the original
    column total (up to a modest clipping range).  This simple post‑processing
    step helps to recover the correct gene‑wise magnitude while keeping the
    Poisson constraint satisfied.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (already in count space).
    orig_gene_sums : np.ndarray, shape (n_genes,)
        Column sums of the *raw* count matrix.
    clip_min, clip_max : float
        Minimal / maximal allowed scaling factor.

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    cur_gene_sums = data.sum(axis=0)

    # avoid division by zero – if a gene disappears set scale to 1
    scale = np.ones_like(orig_gene_sums, dtype=np.float64)
    nz = cur_gene_sums > 0
    scale[nz] = orig_gene_sums[nz] / cur_gene_sums[nz]

    # clip extreme boosts/reductions
    scale = np.clip(scale, clip_min, clip_max)

    # column‑wise multiplication
    return data * scale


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
    beta_shrink=0.02,
    shrink_thresh=0.5,
    blend_alpha=0.85,
    cumulative=True,
    weight_decay=None,
    lowrank_components=None,
    gene_scaling_clip=(0.3, 3.0),
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The algorithm follows the “reverse‑normalisation” order that is mandatory
    for the Poisson constraint, adds adaptive diffusion time, a dispersion‑based
    HVG selection, and a tighter post‑processing pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.
        Default ``max(10, int(0.02 * n_cells))``.
    t : int or None, optional
        Diffusion time (or number of terms in the weighted sum).  If ``None``,
        it is estimated from the second eigenvalue of the diffusion operator.
    n_pca : int, optional
        Number of PCA dimensions for the graph.
        Default ``min(100, n_hvg)``.
    decay : float, optional
        Gaussian kernel decay used by ``graphtools``; default ``0.4``.
    knn_max : int, optional
        Upper bound on neighbours examined during graph building.
        ``None`` → ``knn * 5``.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        Default ``min(4000, int(0.25 * n_genes))``.
    beta_shrink : float, default 0.02
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.5
        Upper bound for values considered “small” in the shrinkage step.
    blend_alpha : float, default 0.85
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).  ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        If ``True`` use the weighted‑cumulative diffusion; otherwise a
        single‑power diffusion of exactly ``t`` steps.
    weight_decay : float or None, optional
        Geometric decay factor for the weighted cumulative diffusion.  If
        ``None`` it is set to the estimated second eigenvalue (clipped to
        ``[0.1, 0.9]``).
    lowrank_components : int or None, optional
        Number of singular vectors kept in the low‑rank post‑processing step.
        ``None`` → ``max(1, n_pca // 2)``.
    gene_scaling_clip : tuple(float, float), optional
        Minimum / maximum allowed per‑gene scaling factor.
        Default ``(0.3, 3.0)``.
    verbose : bool, default False
        If set, prints progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------ hyper‑parameters ------------------------------
    if knn is None:
        knn = max(10, int(0.02 * n_cells))
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 2)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print(
            "[magic_denoise] hyper‑params → knn:",
            knn,
            "decay:",
            decay,
            "knn_max:",
            knn_max,
            "n_hvg:",
            n_hvg,
            "n_pca:",
            n_pca,
            "blend_alpha:",
            blend_alpha,
            "cumulative:",
            cumulative,
            "lowrank_components:",
            lowrank_components,
        )

    # ------------------------------------------------------------------
    # 1️⃣ √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣ Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    # Returns a row‑stochastic matrix (rows sum to 1) and the per‑cell
    # library size in sqrt‑space.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3️⃣ HVG selection – dispersion based (used only for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes used for graph")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣ Build cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣ Adaptive diffusion time and weight_decay
    # ------------------------------------------------------------------
    # Estimate diffusion time from the second eigenvalue if the user did not
    # provide an explicit value.
    if t is None:
        t_est = _estimate_diffusion_t(diff_op)
        t = t_est if t_est is not None else 5
        if verbose:
            print("[magic_denoise] estimated diffusion time t =", t)

    # Set weight_decay based on the eigenvalue (if not explicitly given)
    if weight_decay is None:
        # reuse the same eigen‑value estimate if we have one
        eigen_est = _estimate_diffusion_t(diff_op, target_decay=0.5, max_t=1)
        # the helper above returns a t, not λ; we recompute λ2 directly:
        try:
            vals, _ = eigs(diff_op.T, k=2, which="LM", maxiter=2000, tol=1e-4)
            lam2 = np.real(vals[1])
            weight_decay = float(np.clip(lam2, 0.1, 0.9))
        except Exception:
            weight_decay = 0.5
        if verbose:
            print("[magic_denoise] weight_decay set to", weight_decay)

    # ------------------------------------------------------------------
    # 6️⃣ Diffuse the *full* normalised data
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 7️⃣ Low‑rank reconstruction (helps to suppress residual noise)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank projection (k = {})".format(lowrank_components))
        data = _lowrank_approximation(data, lowrank_components, random_state=rnd)

    # ------------------------------------------------------------------
    # 8️⃣ Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣ Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    data = np.square(data)  # (√‑space)² → count‑scale
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )  # restore per‑cell library size

    # ------------------------------------------------------------------
    # 🔟 Gene‑wise scaling to (approximately) match original column totals
    # ------------------------------------------------------------------
    if gene_scaling_clip is not None:
        if verbose:
            print("[magic_denoise] applying gene‑wise scaling (clip = {})".format(gene_scaling_clip))
        orig_gene_sums = X_arr.sum(axis=0)
        data = _scale_genes_to_original(
            data,
            orig_gene_sums,
            clip_min=gene_scaling_clip[0],
            clip_max=gene_scaling_clip[1],
        )

    # ------------------------------------------------------------------
    # 🔢 Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage (β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # ➕ Zero‑out ultra‑tiny entries (further reduces Poisson NLL)
    # ------------------------------------------------------------------
    tiny_thresh = 1e-4
    data[data < tiny_thresh] = 0.0

    # ------------------------------------------------------------------
    # 🔢 Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚 Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
