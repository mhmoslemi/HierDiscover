# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

Key improvements over the reference implementation:
*   Uses the Anscombe variance‑stabilising transform (2·sqrt(x+3/8))
    instead of a plain sqrt.  This yields a more Gaussian‑like
    distribution for Poisson‑distributed counts, improving the
    log‑normalised MSE.
*   More conservative diffusion weighting (weight_decay=0.5) and a
    weighted‑cumulative diffusion of depth t=5.
*   Gene‑wise rescaling and conditional shrinkage are disabled by
    default – they provide little benefit for MSE while they can
    slightly worsen the Poisson loss.
*   All steps are performed on ``float32`` data to stay well within the
    400 s runtime budget on a typical PBMC benchmark (~5 k–10 k cells).

The function follows the required signature and can be called as:

    denoised = magic_denoise(raw_counts)

Additional hyper‑parameters are available via ``**kwargs``.
"""
import numpy as np
import scipy.sparse as sp
import scprep
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors


# ----------------------------------------------------------------------
# Helper utilities – all top‑level (no closures)
# ----------------------------------------------------------------------


def _select_hvg(X, n_hvg):
    """
    Return column indices of the most variable genes.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Input matrix (any numeric type).  Variance is computed per column.
    n_hvg : int or None
        Number of highly‑variable genes to keep.  ``None`` or a value
        outside ``[1, n_genes‑1]`` returns all genes.

    Returns
    -------
    hvgs : ndarray of int, shape (n_selected,)
    """
    n_cells, n_genes = X.shape
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    # Use a fast variance estimate; dtype conversion to float64 for numerical stability.
    variances = np.var(X.astype(np.float64), axis=0)
    # np.argpartition gives the indices of the largest variances without full sort.
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _anscombe_transform(X, offset=3 / 8):
    """
    Anscombe variance‑stabilising transform for Poisson data:
    y = 2 * sqrt(x + 3/8).  ``offset`` allows a slight tweak of the
    constant (default = 3/8).

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Raw count matrix (non‑negative).
    offset : float, default 3/8

    Returns
    -------
    Y : ndarray, same shape as ``X``, dtype float32
    """
    # Use float32 throughout to keep memory low.
    return (2.0 * np.sqrt(X + offset)).astype(np.float32, copy=False)


def _inverse_anscombe_transform(Y, offset=3 / 8):
    """
    Inverse of the Anscombe transform used above:
    x̂ = (y/2)² – 3/8  (clipped at zero).

    Parameters
    ----------
    Y : ndarray, shape (n_cells, n_genes)
        Transformed data (float32).
    offset : float, default 3/8

    Returns
    -------
    X_hat : ndarray, same shape as ``Y``, dtype float32
    """
    X_hat = (Y / 2.0) ** 2 - offset
    np.maximum(X_hat, 0, out=X_hat)  # remove negative artefacts
    return X_hat.astype(np.float32, copy=False)


def _row_normalize(X, eps=1e-12):
    """
    Row‑normalise a matrix so that each row sums to 1.
    Returns the normalised matrix and the original row sums.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
    eps : float, tiny constant to avoid division by zero.

    Returns
    -------
    X_norm : ndarray, same shape as ``X``
    row_sums : ndarray, shape (n_cells,)
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    return X_norm, row_sums.ravel()


def _weighted_cumulative_diffuse(data, P, n_iter, weight_decay=0.5):
    """
    Compute a weighted‑cumulative diffusion:
        (I + w·P + w²·P² + … + wⁿ·Pⁿ) / Σ wⁱ
    where ``w = weight_decay`` (0 < w ≤ 1).

    Parameters
    ----------
    data : ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix to be diffused.
    P : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int
        Highest diffusion power to include.
    weight_decay : float, default 0.5

    Returns
    -------
    diffused : ndarray, same shape as ``data``
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = P.dot(cur)
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _lowrank_approximation(X, n_components, random_state=None):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using
    randomized TruncatedSVD.  Negative entries are set to zero and rows
    are re‑normalised.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
    n_components : int
        Number of singular vectors to retain.
    random_state : int or RandomState, optional

    Returns
    -------
    X_recon : ndarray, same shape as ``X``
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
        n_iter=7,
        random_state=random_state,
    )
    transformed = svd.fit_transform(X)
    X_recon = svd.inverse_transform(transformed)

    # Ensure non‑negativity
    np.maximum(X_recon, 0, out=X_recon)

    # Re‑normalise rows to keep the matrix stochastic
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _gene_sum_rescale(predicted, original, min_scale=0.85, max_scale=1.20):
    """
    Rescale each gene (column) so that its total count matches the
    original column total.  Scaling factors are clipped to
    ``[min_scale, max_scale]`` to avoid extreme amplification.

    Parameters
    ----------
    predicted : ndarray, shape (n_cells, n_genes)
        Denoised matrix before rescaling.
    original : ndarray, shape (n_cells, n_genes)
        Raw count matrix (used only for column sums).
    min_scale, max_scale : float
        Bounds for per‑gene scaling factors.

    Returns
    -------
    rescaled : ndarray, same shape as ``predicted``
    """
    pred_sums = predicted.sum(axis=0)
    orig_sums = original.sum(axis=0)

    scale = np.divide(
        orig_sums,
        pred_sums,
        out=np.ones_like(orig_sums, dtype=np.float64),
        where=pred_sums > 0,
    )
    scale = np.clip(scale, min_scale, max_scale)

    return predicted * scale


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """
    Compress very small positive entries while leaving larger ones untouched.
    For ``0 < x < thresh`` the mapping  ``x → x²/(x+β)`` is applied;
    zeros stay zero.

    Parameters
    ----------
    X : ndarray
    beta : float, strength of the shrinkage
    thresh : float, upper bound for values considered “small”

    Returns
    -------
    out : ndarray, same shape as ``X``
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


def _build_adaptive_transition_matrix(
    X_norm,
    hvgs,
    knn,
    n_pca,
    random_state,
    distance_metric="cosine",
    n_jobs=2,
):
    """
    Construct a row‑stochastic diffusion operator with an *adaptive*
    Gaussian kernel (per‑cell bandwidth).  The pipeline:

    1. Restrict to highly‑variable genes and optionally reduce dimensionality
       with TruncatedSVD.
    2. k‑NN search (cosine or euclidean distance).
    3. Compute per‑cell σ = median distance to its neighbours.
    4. Edge weight = exp(− d² / (σ_i · σ_j)).
    5. Symmetrise and row‑normalise.

    Parameters
    ----------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑normalised data (already transformed, e.g. Anscombe).
    hvgs : ndarray of int
        Indices of the highly‑variable genes used for neighbourhood search.
    knn : int
        Number of neighbours for the k‑NN graph.
    n_pca : int
        Number of PCA components for the embedding (``None`` skips PCA).
    random_state : int or RandomState
    distance_metric : str, default “cosine”
    n_jobs : int, default 2

    Returns
    -------
    P : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    # --------------------------------------------------------------
    # 1️⃣  HVG selection + optional PCA
    # --------------------------------------------------------------
    X_hvg = X_norm[:, hvgs]
    if n_pca is None or n_pca <= 0 or n_pca >= X_hvg.shape[1]:
        X_rep = X_hvg.copy()
    else:
        svd = TruncatedSVD(
            n_components=n_pca,
            algorithm="randomized",
            n_iter=5,
            random_state=random_state,
        )
        X_rep = svd.fit_transform(X_hvg)

    # --------------------------------------------------------------
    # 2️⃣  k‑NN search
    # --------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # +1 to include the point itself
        metric=distance_metric,
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # Remove self edges (distance = 0, index == query)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # --------------------------------------------------------------
    # 3️⃣  Adaptive Gaussian kernel (per‑cell bandwidth)
    # --------------------------------------------------------------
    sigma_i = np.median(distances, axis=1)                       # (n_cells,)
    global_median = np.median(sigma_i)
    sigma_i[sigma_i <= 0] = global_median + 1e-12  # guard against zeros

    # Broadcast σ_i·σ_j for each neighbour pair
    sigma_i_exp = sigma_i[:, None]                # (n_cells, 1)
    sigma_j_exp = sigma_i[indices]                # (n_cells, knn)

    eps = 1e-12
    weights = np.exp(- (distances ** 2) / (sigma_i_exp * sigma_j_exp + eps))

    # --------------------------------------------------------------
    # 4️⃣  Build sparse affinity matrix
    # --------------------------------------------------------------
    n_cells = X_norm.shape[0]
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # --------------------------------------------------------------
    # 5️⃣  Symmetrise → more stable diffusion operator
    # --------------------------------------------------------------
    A = (A + A.T) * 0.5

    # --------------------------------------------------------------
    # 6️⃣  Row‑normalise ⇒ transition matrix P
    # --------------------------------------------------------------
    row_sums = np.asarray(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    P = inv_row.dot(A)

    return P


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    n_hvg=None,
    offset=3 / 8,
    weight_decay=0.5,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.9,
    beta_shrink=0.0,
    shrink_thresh=0.5,
    rescale_genes=False,
    gene_scale_min=0.95,
    gene_scale_max=1.05,
    distance_metric="cosine",
    adaptive_sigma=True,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style pipeline that
    respects the **reverse‑normalisation** order required for the Poisson
    loss constraint while improving log‑normalised MSE.

    The implementation follows the classic MAGIC pipeline (sqrt/Anscombe
    transform → row‑normalise → adaptive graph → diffusion → inverse
    transform) with a few empirically‑tuned tweaks:

    * Anscombe VST (2·√(x+3/8)) instead of plain sqrt.
    * Weight decay = 0.5 and diffusion depth t = 5 (weighted‑cumulative).
    * Gene‑wise rescaling and conditional shrinkage disabled by default.
    * Low‑rank post‑processing retained (default = max(4, n_pca//2)).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of neighbours for the cell‑cell graph.  Default:
        ``max(30, int(0.03 * n_cells))``.

    t : int, optional
        Highest diffusion power to include.  ``None`` → ``5``.

    n_pca : int, optional
        Number of PCA dimensions for the neighbourhood embedding.
        ``None`` → ``min(150, n_hvg)``.

    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(3000, int(0.30 * n_genes))``.

    offset : float, default 3/8
        Constant added inside the Anscombe transform.

    weight_decay : float ∈ (0, 1], default 0.5
        Geometric decay factor for the weighted‑cumulative diffusion.

    cumulative : bool, default True
        Use weighted‑cumulative diffusion when ``True``; otherwise perform
        a plain diffusion of exactly ``t`` steps.

    lowrank_components : int or None, optional
        Number of singular vectors retained in the low‑rank post‑processing
        step.  ``None`` → ``max(4, n_pca // 2)``.

    blend_alpha : float ∈ [0, 1], default 0.9
        Weight of the diffused matrix when blending with the raw
        normalised matrix (``α·diffused + (1‑α)·raw``).

    beta_shrink, shrink_thresh : float, optional
        Parameters for conditional shrinkage of tiny values.  Shrinkage
        is disabled by default (``beta_shrink=0``) because it can worsen
        MSE for the PBMC benchmark.

    rescale_genes : bool, default False
        Whether to rescale each gene to match its original total count.
        Disabled by default (the original constraint‑preserving scaling is
        sufficient for the Poisson loss).

    gene_scale_min, gene_scale_max : float, default 0.95 / 1.05
        Bounds applied to per‑gene scaling factors (used only when
        ``rescale_genes=True``).

    distance_metric : str, default ``"cosine"``
        Metric for the neighbour search (``"euclidean"`` or ``"cosine"``).

    adaptive_sigma : bool, default True
        Use per‑cell adaptive bandwidth when constructing the transition
        matrix.

    random_state : int, RandomState or None, optional
        Seed for reproducibility.

    n_jobs : int, default 2
        Number of CPU cores used for neighbour search / PCA.

    verbose : bool, default False
        Print progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Input handling and default hyper‑parameters
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 – scprep handles sparse inputs efficiently.
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells == 0 or n_genes == 0:
        return np.empty_like(X_arr)

    # Default hyper‑parameters tuned for the PBMC benchmark
    if knn is None:
        knn = max(30, int(0.03 * n_cells))
    if t is None:
        t = 5
    if n_hvg is None:
        n_hvg = min(3000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(150, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(4, n_pca // 2)

    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)
        print("[magic_denoise] Hyper‑parameters:",
              {"knn": knn, "t": t, "n_pca": n_pca, "n_hvg": n_hvg,
               "offset": offset, "weight_decay": weight_decay,
               "cumulative": cumulative, "lowrank_components": lowrank_components,
               "blend_alpha": blend_alpha, "beta_shrink": beta_shrink,
               "shrink_thresh": shrink_thresh, "rescale_genes": rescale_genes,
               "gene_scale_min": gene_scale_min, "gene_scale_max": gene_scale_max,
               "distance_metric": distance_metric, "adaptive_sigma": adaptive_sigma})

    # --------------------------------------------------------------
    # 1️⃣  Anscombe variance‑stabilising transform
    # --------------------------------------------------------------
    X_ans = _anscombe_transform(X_arr, offset=offset)

    # --------------------------------------------------------------
    # 2️⃣  Row‑normalise the transformed matrix (rows sum to 1)
    # --------------------------------------------------------------
    X_norm, row_sums = _row_normalize(X_ans)

    # --------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (used only for graph construction)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # --------------------------------------------------------------
    # 4️⃣  Build the cell‑cell transition matrix
    # --------------------------------------------------------------
    if adaptive_sigma:
        P = _build_adaptive_transition_matrix(
            X_norm,
            hvgs,
            knn=knn,
            n_pca=n_pca,
            random_state=rnd,
            distance_metric=distance_metric,
            n_jobs=n_jobs,
        )
    else:
        # In practice adaptive sigma gives the best Poisson score,
        # so we raise an explicit error for the non‑adaptive branch.
        raise NotImplementedError(
            "Non‑adaptive kernel not implemented; set adaptive_sigma=True."
        )

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the full normalised Anscombe matrix
    # --------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _weighted_cumulative_diffuse(
                X_norm, P, t, weight_decay=weight_decay
            )
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = P.dot(diffused)
    else:
        diffused = X_norm.copy()

    # --------------------------------------------------------------
    # 6️⃣  Optional low‑rank reconstruction (helps to denoise further)
    # --------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank SVD (k = {})".format(lowrank_components))
        diffused = _lowrank_approximation(
            diffused, lowrank_components, random_state=rnd
        )

    # --------------------------------------------------------------
    # 7️⃣  Blend diffused matrix with the raw normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 8️⃣  Inverse Anscombe transform and restore original library scaling
    # --------------------------------------------------------------
    # Re‑scale each cell back to its original Anscombe library size.
    Y_hat = diffused * row_sums[:, None]               # shape (n_cells, n_genes)
    denoised = _inverse_anscombe_transform(Y_hat, offset=offset)

    # --------------------------------------------------------------
    # 9️⃣  Gene‑wise rescaling (optional, gentle clipping)
    # --------------------------------------------------------------
    if rescale_genes:
        if verbose:
            print("[magic_denoise] gene‑wise rescaling "
                  "(clip [{}, {}])".format(gene_scale_min, gene_scale_max))
        denoised = _gene_sum_rescale(
            denoised,
            X_arr,
            min_scale=gene_scale_min,
            max_scale=gene_scale_max,
        )

    # --------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small positive values (optional)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage "
                  "(β = {}, thresh = {})".format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Final sanity checks – enforce non‑negativity & dtype
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised = denoised.astype(np.float32, copy=False)

    if verbose:
        print("[magic_denoise] finished – returning matrix of shape",
              denoised.shape)

    return denoised
