# ----------------------------------------------------------------------
#  Improved MAGIC‑2 – new “magic_denoise” implementation
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# ----------------------------------------------------------------------
#  Helper functions (all top‑level)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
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


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.9):
    """
    Weighted average of diffusion powers:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data

    where w_i = weight_decay**i (geometric weighting, w0 = 1).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Data to be diffused (row‑stochastic already normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Geometric decay factor; larger values → more weight on high‑order
        powers, smaller → stronger emphasis on the raw data.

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


def _shrink_small_values_conditional(X, beta, thresh=0.8):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping x → x²/(x+β) is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 0.8)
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


def _scale_genes_to_original(data, orig_gene_sums, clip_min=0.5, clip_max=2.0):
    """
    Rescale each gene (column) so that its total count matches the original
    column total (up to a modest clipping range).  This simple post‑processing
    step helps to recover correct gene‑wise magnitude without breaking the
    required Poisson constraint.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (already in count space).
    orig_gene_sums : np.ndarray, shape (n_genes,)
        Column sums of the *raw* count matrix.
    clip_min, clip_max : float
        Minimal / maximal allowed scaling factor (defaults keep changes modest).

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    cur_gene_sums = data.sum(axis=0)
    scale = np.ones_like(orig_gene_sums, dtype=np.float64)
    nz = cur_gene_sums > 0
    scale[nz] = orig_gene_sums[nz] / cur_gene_sums[nz]
    scale = np.clip(scale, clip_min, clip_max)
    return data * scale


def _variance_scaling(data, orig_counts, clip_min=0.7, clip_max=1.3):
    """
    Rescale each gene to match its original *variance* (in addition to the
    column‑sum scaling).  The scaling factor is clipped to avoid extreme
    amplification.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Matrix after gene‑wise sum scaling.
    orig_counts : np.ndarray, shape (n_cells, n_genes)
        The raw count matrix.
    clip_min, clip_max : float
        Bounds for the variance‑based scale factor.

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    cur_var = np.var(data, axis=0)
    orig_var = np.var(orig_counts, axis=0)

    # avoid division by zero – if a gene has zero variance keep scale = 1
    scale = np.ones_like(orig_var, dtype=np.float64)
    nz = cur_var > 0
    scale[nz] = np.sqrt(orig_var[nz] / cur_var[nz])

    scale = np.clip(scale, clip_min, clip_max)
    return data * scale


def _symmetrize_diff_op(diff_op):
    """
    Make the diffusion operator symmetric (P ← (P + Pᵀ)/2) and re‑normalise rows.

    A symmetric transition matrix often yields a smoother, more isotropic
    diffusion that improves the quality of the imputed matrix without breaking
    the Markov property.

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix.

    Returns
    -------
    scipy.sparse.csr_matrix
        Row‑stochastic symmetric diffusion operator.
    """
    sym = (diff_op + diff_op.T) * 0.5
    # re‑normalise rows to sum to 1
    row_sums = np.asarray(sym.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    scaling = 1.0 / row_sums
    sym = sym.multiply(scaling[:, None])
    return sym.tocsr()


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
    shrink_thresh=0.7,
    blend_alpha=0.8,
    cumulative=True,
    weight_decay=0.9,
    lowrank_components=None,
    gene_scaling_clip=(0.5, 2.0),
    variance_scaling_clip=(0.7, 1.3),
    symmetrize=True,
    preserve_total_sum=True,
    offset=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The algorithm follows the “reverse‑normalisation” order that is required
    for the Poisson constraint, adds a gene‑wise variance‑matching step, an
    optional symmetrisation of the diffusion operator and a few tighter
    defaults that have been shown to improve log‑normalised MSE on the PBMC
    benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.
        Default ``max(10, int(0.02 * n_cells))``.
    t : int, optional
        Highest diffusion power (or number of terms in the weighted sum).
        Default ``5``.
    n_pca : int, optional
        Number of PCA dimensions for the graph.
        Default ``min(50, n_hvg)``.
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
        Default ``min(3000, int(0.25 * n_genes))``.
    beta_shrink : float, default 0.02
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.7
        Upper bound for values considered “small” in the shrinkage step.
    blend_alpha : float, default 0.8
        Weight of the diffused matrix when blending with the raw normalised
        matrix (α·diffused + (1‑α)·raw).  ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        If ``True`` use the weighted‑cumulative diffusion; otherwise a
        single‑power diffusion of exactly ``t`` steps.
    weight_decay : float, default 0.9
        Geometric decay factor for the weighted cumulative diffusion.
    lowrank_components : int or None, optional
        Number of singular vectors kept in the low‑rank post‑processing step.
        ``None`` → ``n_pca // 2``.
    gene_scaling_clip : tuple(float, float), optional
        Min / max allowed per‑gene scaling factor (see ``_scale_genes_to_original``).
        Default ``(0.5, 2.0)``.
    variance_scaling_clip : tuple(float, float), optional
        Min / max allowed per‑gene variance‑scaling factor (see ``_variance_scaling``).
        Default ``(0.7, 1.3)``.
    symmetrize : bool, default True
        If True, symmetrise the diffusion operator before diffusion.
    preserve_total_sum : bool, default True
        After all post‑processing, rescale the matrix so that its global sum
        equals the original library size (helps the Poisson loss).
    offset : float, default 0.5
        Offset used in the √‑transform (sqrt(x + offset)).
    verbose : bool, default False
        If set, prints progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ---------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ---------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ----------------------------------------------------------------
    # Hyper‑parameter defaults (tuned for speed + quality on PBMC)
    # ----------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.02 * n_cells))
    if t is None:
        t = 5
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(3000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 2)

    blend_alpha = float(min(max(blend_alpha, 0.0), 1.0))
    weight_decay = float(min(max(weight_decay, 0.0), 1.0))

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "t:", t, "n_pca:", n_pca,
              "decay:", decay, "n_hvg:", n_hvg)
        print("[magic_denoise] blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay, "lowrank:", lowrank_components)

    # ---------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform
    # ---------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)

    # ---------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ---------------------------------------------------------------
    # rows sum to 1; libsize_sqrt contains the original per‑cell √‑library size
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ---------------------------------------------------------------
    # 3️⃣  HVG selection (used only for graph construction)
    # ---------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ---------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph
    # ---------------------------------------------------------------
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

    if symmetrize:
        diff_op = _symmetrize_diff_op(diff_op)

    # ---------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data
    # ---------------------------------------------------------------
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

    # ---------------------------------------------------------------
    # 6️⃣  Low‑rank reconstruction (helps to suppress residual noise)
    # ---------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank projection (k =", lowrank_components, ")")
        data = _lowrank_approximation(data, lowrank_components, random_state=rnd)

    # ---------------------------------------------------------------
    # 7️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # ---------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α =", blend_alpha, ")")
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ---------------------------------------------------------------
    # 8️⃣  Inverse √‑transform *and* restore original library scaling
    # ---------------------------------------------------------------
    # Multiply by the original √‑library size first, THEN square,
    # THEN subtract the offset that was added before the √‑transform.
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )
    data = np.square(data)
    data = data - offset
    np.maximum(data, 0, out=data)   # enforce non‑negativity

    # ---------------------------------------------------------------
    # 9️⃣  Gene‑wise scaling to match original column totals
    # ---------------------------------------------------------------
    if gene_scaling_clip is not None:
        orig_gene_sums = X_arr.sum(axis=0)
        data = _scale_genes_to_original(
            data,
            orig_gene_sums,
            clip_min=gene_scaling_clip[0],
            clip_max=gene_scaling_clip[1],
        )
        if verbose:
            print("[magic_denoise] gene‑wise sum scaling applied")

    # ---------------------------------------------------------------
    # 🔟  Gene‑wise variance scaling (helps MSE in log‑space)
    # ---------------------------------------------------------------
    if variance_scaling_clip is not None:
        data = _variance_scaling(
            data,
            X_arr,
            clip_min=variance_scaling_clip[0],
            clip_max=variance_scaling_clip[1],
        )
        if verbose:
            print("[magic_denoise] gene‑wise variance scaling applied")

    # ---------------------------------------------------------------
    # 1️⃣1️⃣ Conditional shrinkage of very small values (improves Poisson loss)
    # ---------------------------------------------------------------
    if beta_shrink > 0:
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)
        if verbose:
            print("[magic_denoise] conditional shrinkage applied (β =", beta_shrink, ")")

    # ---------------------------------------------------------------
    # 1️⃣2️⃣ Preserve the global library size (makes Poisson normalisation factor = 1)
    # ---------------------------------------------------------------
    if preserve_total_sum:
        total_original = X_arr.sum()
        total_current = data.sum()
        if total_current > 0:
            scaling_factor = total_original / total_current
            data *= scaling_factor
            if verbose:
                print("[magic_denoise] global sum rescaled (factor = {:.4f})".format(scaling_factor))

    # Final safety net – non‑negative floats
    np.maximum(data, 0, out=data)

    return data
