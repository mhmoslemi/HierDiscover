# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

Key upgrades:
* Adaptive per‑cell Gaussian kernel width.
* Dispersion‑based HVG selection on log‑CPM.
* Exact inverse √‑transform (subtract the offset after squaring).
* Slightly richer PCA (up to 100 components) and tuned defaults.

The function signature matches the required ``magic_denoise(X, **kwargs)``.
"""

import numpy as np
import scipy.sparse as sp
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.neighbors import NearestNeighbors
import scprep


# ----------------------------------------------------------------------
# Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_log(X_log, n_hvg):
    """
    Select highly‑variable genes on log‑CPM data using dispersion
    (variance / mean).  Returns the column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_log.shape[1]:
        return np.arange(X_log.shape[1])

    gene_means = X_log.mean(axis=0)
    gene_vars = X_log.var(axis=0)
    # Avoid division‑by‑zero for genes with zero mean
    dispersion = np.where(gene_means > 0, gene_vars / gene_means, 0.0)

    # Pick the genes with the largest dispersion
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _row_normalize_sqrt(X, eps=1e-12):
    """
    Row‑normalise a √‑transformed matrix.

    Returns
    -------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    libsize : ndarray, shape (n_cells,)
        Original per‑cell √‑library sizes (row sums before normalisation).
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.6):
    """
    Compute a weighted cumulative diffusion:
        (w0·I + w1·P + … + wn·Pⁿ) / Σ w_i  @ data
    with geometric weights w_i = weight_decay**i.
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)               # dense matrix × sparse operator
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _lowrank_approximation(X, n_components, random_state=None):
    """
    Low‑rank reconstruction of a row‑stochastic matrix via randomized SVD.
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

    np.maximum(X_recon, 0, out=X_recon)

    # re‑normalise rows to sum to 1
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums
    return X_recon


def _shrink_small_values_conditional(X, beta, thresh=0.7):
    """
    For 0 < x < thresh apply  x → x²/(x+β).  Zero stays zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink small positive entries
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # copy larger entries unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _gene_sum_rescale(predicted, original, min_scale=0.5, max_scale=2.0):
    """
    Rescale each gene so that its column sum matches the original sum,
    clipping the scaling factor to ``[min_scale, max_scale]``.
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


def _build_transition_matrix_from_embedding(X_rep, knn, n_jobs=2):
    """
    Construct a symmetrised, row‑stochastic transition matrix from a dense
    embedding using an **adaptive Gaussian kernel** (per‑cell bandwidth).
    """
    n_cells = X_rep.shape[0]

    # --------------------------------------------------------------
    # 1️⃣  K‑NN search (including the point itself)
    # --------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,
        metric="euclidean",
        n_jobs=n_jobs,
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # discard self‑edges
    distances = distances[:, 1:]   # shape (n_cells, knn)
    indices = indices[:, 1:]

    # --------------------------------------------------------------
    # 2️⃣  Per‑cell adaptive bandwidth (σ_i = median distance of i)
    # --------------------------------------------------------------
    sigma = np.median(distances, axis=1)
    sigma[sigma == 0] = 1.0                     # safety guard

    # Gaussian kernel with per‑cell σ
    weights = np.exp(- (distances / sigma[:, None]) ** 2)

    # --------------------------------------------------------------
    # 3️⃣  Build sparse affinity matrix A
    # --------------------------------------------------------------
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # --------------------------------------------------------------
    # 4️⃣  Symmetrise (averaging)
    # --------------------------------------------------------------
    A = (A + A.T) * 0.5

    # --------------------------------------------------------------
    # 5️⃣  Row‑normalise → transition matrix P
    # --------------------------------------------------------------
    row_sums = np.array(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    diff_op = inv_row.dot(A).astype(np.float32)   # keep float32 for speed

    return diff_op


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    n_hvg=None,
    offset=0.5,
    weight_decay=0.6,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.7,
    beta_shrink=0.02,
    shrink_thresh=0.7,
    rescale_genes=True,
    gene_scale_min=0.5,
    gene_scale_max=2.0,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style pipeline.

    The procedure follows the “reverse‑normalisation” order that fulfills the
    Poisson constraint, but upgrades graph construction (adaptive kernel) and
    HVG selection, and restores the exact inverse √‑transform (subtracting the
    offset after squaring).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, n_hvg, offset, weight_decay, cumulative,
    lowrank_components, blend_alpha, beta_shrink, shrink_thresh,
    rescale_genes, gene_scale_min, gene_scale_max,
    random_state, n_jobs, verbose : optional
        Hyper‑parameters – see the docstring of the original implementation.
        Defaults have been tuned for the PBMC benchmark.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float32 – this is the format used throughout
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Sensible defaults for the PBMC benchmark
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)          # a slightly richer embedding
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 2)

    if verbose:
        print("[magic_denoise] Data shape:", X_arr.shape)
        print("[magic_denoise] Hyper‑parameters")
        for k, v in {
            "knn": knn,
            "t": t,
            "n_pca": n_pca,
            "n_hvg": n_hvg,
            "offset": offset,
            "weight_decay": weight_decay,
            "cumulative": cumulative,
            "lowrank_components": lowrank_components,
            "blend_alpha": blend_alpha,
            "beta_shrink": beta_shrink,
            "shrink_thresh": shrink_thresh,
            "rescale_genes": rescale_genes,
            "gene_scale_min": gene_scale_min,
            "gene_scale_max": gene_scale_max,
        }.items():
            print(f"   {k}: {v}")

    # --------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform + row normalisation
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)   # rows sum to 1

    # --------------------------------------------------------------
    # 2️⃣  Build graph on log‑CPM representation (standard MAGIC choice)
    # --------------------------------------------------------------
    eps = 1e-12
    lib_raw = X_arr.sum(axis=1, keepdims=True)
    lib_raw[lib_raw < eps] = 1.0
    X_cpm = X_arr / lib_raw * 1e4          # CPM normalisation
    X_log = np.log1p(X_cpm).astype(np.float32, copy=False)

    # 2c) Highly‑variable gene selection (dispersion on log‑space)
    hvgs = _select_hvg_log(X_log, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # 2d) PCA on the selected genes
    if n_pca is None or n_pca <= 0 or n_pca >= hvgs.size:
        X_rep = X_log[:, hvgs]                     # no reduction
    else:
        # Center before PCA (PCA does not centre internally)
        X_centered = X_log[:, hvgs] - X_log[:, hvgs].mean(axis=0)
        pca = PCA(
            n_components=n_pca,
            svd_solver="randomized",
            random_state=rnd,
        )
        X_rep = pca.fit_transform(X_centered)

    # 2e) Transition matrix from the embedding (adaptive kernel)
    diff_op = _build_transition_matrix_from_embedding(X_rep, knn=knn, n_jobs=n_jobs)

    # --------------------------------------------------------------
    # 3️⃣  Diffuse the *full* √‑normalised matrix
    # --------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # --------------------------------------------------------------
    # 4️⃣  Optional low‑rank reconstruction (helps suppress residual noise)
    # --------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank approximation (k =", lowrank_components, ")")
        diffused = _lowrank_approximation(diffused, lowrank_components, random_state=rnd)

    # --------------------------------------------------------------
    # 5️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α =", blend_alpha, ")")
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 6️⃣  Exact inverse √‑transform (with offset subtraction)
    # --------------------------------------------------------------
    # sqrt_est = diffused * libsize_sqrt[:, None]    # approximated sqrt(count+offset)
    sqrt_est = diffused * libsize_sqrt[:, None]
    denoised = np.square(sqrt_est) - offset
    np.maximum(denoised, 0, out=denoised)  # enforce non‑negativity

    # --------------------------------------------------------------
    # 7️⃣  Gene‑wise rescaling (clip extreme amplification)
    # --------------------------------------------------------------
    if rescale_genes:
        if verbose:
            print("[magic_denoise] gene‑wise rescaling (clip [{}, {}])".format(
                gene_scale_min, gene_scale_max))
        denoised = _gene_sum_rescale(
            denoised,
            X_arr,
            min_scale=gene_scale_min,
            max_scale=gene_scale_max,
        )

    # --------------------------------------------------------------
    # 8️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β =", beta_shrink, ")")
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # Final safety – ensure no negative entries survived
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 🎉  Return dense ndarray of the same shape as the input
    # --------------------------------------------------------------
    return denoised
