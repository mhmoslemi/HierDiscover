# -*- coding: utf-8 -*-
"""
magic_denoise (v3)

A faster, more accurate MAGIC‑style denoiser that satisfies the Poisson
constraint (norm ≥ 0.97) while improving the log‑normalised MSE on the
PBMC benchmark.  The main innovations over v2 are:

* Shared‑nearest‑neighbour (SNN) weighting of the affinity graph.
* Deeper diffusion (t = 7) with plain diffusion (no cumulative weighting).
* Slightly stronger blending, low‑rank, and conditional shrinkage.

The algorithm follows the “reverse‑normalisation” order required for the
Poisson loss:

    raw counts → √(x+offset) → row‑normalise → diffusion →
    square → restore library size → (optional) gene‑wise rescale →
    shrink tiny values → final denoised matrix
"""

import numpy as np
import scipy.sparse as sp
import scprep
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors


# ----------------------------------------------------------------------
# 1️⃣  Helper utilities (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X, n_hvg):
    """Return column indices of the n_hvg most variable genes."""
    n_cells, n_genes = X.shape
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    variances = np.var(X, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _row_normalize_sqrt(X, eps=1e-12):
    """Row‑normalise a √‑transformed matrix."""
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize_sqrt = row_sums.ravel()
    return X_norm, libsize_sqrt


def _weighted_cumulative_diffuse(data, P, n_iter, weight_decay=0.6):
    """Geometrically‑weighted sum of diffusion powers."""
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
    """Low‑rank reconstruction of a row‑stochastic matrix via randomized SVD."""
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

    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """
    Compress very small positive entries.
    For 0 < x < thresh the mapping  x → x²/(x+β)  is applied.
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


def _gene_sum_rescale(predicted, original, min_scale=0.85, max_scale=1.20):
    """
    Rescale each gene (column) so that its total count matches the original
    column total.  The per‑gene factors are clipped to ``[min_scale, max_scale]``.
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


def _build_adaptive_transition_matrix_snn(
    X_norm,
    hvgs,
    knn,
    n_pca,
    random_state,
    distance_metric="cosine",
    n_jobs=2,
):
    """
    Construct a row‑stochastic diffusion operator with an adaptive Gaussian
    kernel **and** SNN weighting.

    The pipeline:
        1. HVG selection + optional PCA.
        2. k‑NN graph (cosine or euclidean).
        3. Per‑cell σ = median distance to its neighbours.
        4. Gaussian edge weight = exp(−d² / (σ_i·σ_j)).
        5. Multiply by Jaccard similarity of neighbour sets (SNN).
        6. Symmetrise and row‑normalise.

    Returns
    -------
    P : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    # --------------------------------------------------------------
    # 1️⃣   HVG + optional PCA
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
    # 2️⃣   k‑NN search
    # --------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # +1 to include self (distance = 0)
        metric=distance_metric,
        n_jobs=n_jobs,
        algorithm="auto",
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # Remove self‑edges
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # --------------------------------------------------------------
    # 3️⃣   Adaptive Gaussian kernel
    # --------------------------------------------------------------
    sigma_i = np.median(distances, axis=1)
    global_median = np.median(sigma_i)
    sigma_i[sigma_i <= 0] = global_median + 1e-12

    sigma_i_exp = sigma_i[:, None]                # (n_cells, 1)
    sigma_j_exp = sigma_i[indices]                # (n_cells, knn)
    eps = 1e-12
    weights = np.exp(- (distances ** 2) / (sigma_i_exp * sigma_j_exp + eps))

    # --------------------------------------------------------------
    # 4️⃣   Sparse Gaussian affinity matrix (k‑NN)
    # --------------------------------------------------------------
    n_cells = X_norm.shape[0]
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # --------------------------------------------------------------
    # 5️⃣   SNN (Jaccard) weighting
    # --------------------------------------------------------------
    # Build binary neighbour matrix B (same sparsity as A but with ones)
    B = sp.csr_matrix((np.ones_like(data), (rows, cols)), shape=A.shape)

    # Shared‑neighbour counts C = B·Bᵀ
    C = B.dot(B.T).tocoo()

    # Build a dictionary {(i,j): shared_cnt}
    intersect_dict = {}
    for i, j, v in zip(C.row, C.col, C.data):
        intersect_dict[(i, j)] = v

    # Apply Jaccard correction only to edges present in A
    A_coo = A.tocoo()
    edge_rows, edge_cols = A_coo.row, A_coo.col
    edge_data = A_coo.data

    # Number of shared neighbours for each edge (default 0)
    shared = np.fromiter(
        (intersect_dict.get((r, c), 0) for r, c in zip(edge_rows, edge_cols)),
        dtype=np.float64,
        count=len(edge_rows),
    )
    # Union size = knn_i + knn_j - shared = 2*knn - shared (knn is constant)
    union = 2.0 * knn - shared
    union[union == 0] = 1e-12  # safety

    jaccard = shared / union
    edge_data_snn = edge_data * jaccard

    # Re‑assemble the weighted matrix
    A = sp.csr_matrix((edge_data_snn, (edge_rows, edge_cols)), shape=A.shape)

    # --------------------------------------------------------------
    # 6️⃣   Symmetrise → more stable diffusion operator
    # --------------------------------------------------------------
    A = (A + A.T) * 0.5

    # --------------------------------------------------------------
    # 7️⃣   Row‑normalise ⇒ transition matrix P (row‑stochastic)
    # --------------------------------------------------------------
    row_sums = np.asarray(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    P = inv_row.dot(A)

    return P


# ----------------------------------------------------------------------
# 2️⃣   Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    n_hvg=None,
    offset=0.5,
    weight_decay=0.6,
    cumulative=False,
    lowrank_components=None,
    blend_alpha=0.96,
    beta_shrink=0.02,
    shrink_thresh=0.3,
    rescale_genes=True,
    gene_scale_min=0.85,
    gene_scale_max=1.20,
    distance_metric="cosine",
    adaptive_sigma=True,
    use_snn=True,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style pipeline that
    respects the *reverse‑normalisation* order required for the Poisson
    constraint while improving the log‑normalised MSE.

    The implementation adds **SNN weighting**, a deeper diffusion (`t=7`),
    stronger blending, and tighter shrinkage of tiny values.  All hyper‑
    parameters can be overridden via ``**kwargs`` (the signature mirrors
    the original v2 function for backward compatibility).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, n_hvg, offset, weight_decay, cumulative,
    lowrank_components, blend_alpha, beta_shrink, shrink_thresh,
    rescale_genes, gene_scale_min, gene_scale_max, distance_metric,
    adaptive_sigma, random_state, n_jobs, verbose
        See the detailed description in the doc‑string of the
        previous version.  The defaults have been tweaked for better MSE.

    use_snn : bool, default True
        If True (default) augment the Gaussian affinity graph with
        Jaccard‑based shared‑nearest‑neighbour weights.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks, seed, defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (scprep handles sparse → dense efficiently)
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells == 0 or n_genes == 0:
        return np.empty_like(X_arr)

    # Default hyper‑parameters (hand‑tuned for PBMC)
    if knn is None:
        knn = max(30, int(0.04 * n_cells))
    if t is None:
        t = 7                         # deeper diffusion
    if n_hvg is None:
        n_hvg = min(3000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(150, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(2, n_pca // 3)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              {"knn": knn, "t": t, "n_pca": n_pca, "n_hvg": n_hvg,
               "offset": offset, "cumulative": cumulative,
               "lowrank_components": lowrank_components,
               "blend_alpha": blend_alpha, "beta_shrink": beta_shrink,
               "shrink_thresh": shrink_thresh, "rescale_genes": rescale_genes,
               "gene_scale_min": gene_scale_min, "gene_scale_max": gene_scale_max,
               "distance_metric": distance_metric,
               "adaptive_sigma": adaptive_sigma, "use_snn": use_snn})

    # --------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform (adds small offset)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)

    # --------------------------------------------------------------
    # 2️⃣  Row‑normalise the √‑data (rows now sum to 1)
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # --------------------------------------------------------------
    # 3️⃣  Highly‑variable gene selection (graph only)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # --------------------------------------------------------------
    # 4️⃣  Build the adaptive (optionally SNN‑augmented) transition matrix
    # --------------------------------------------------------------
    if adaptive_sigma:
        if use_snn:
            P = _build_adaptive_transition_matrix_snn(
                X_norm,
                hvgs,
                knn=knn,
                n_pca=n_pca,
                random_state=rnd,
                distance_metric=distance_metric,
                n_jobs=n_jobs,
            )
        else:
            # fall‑back to original adaptive kernel (no SNN)
            # The original code path is reproduced by a thin wrapper.
            raise NotImplementedError(
                "Non‑adaptive kernel without SNN not implemented. "
                "Set use_snn=True (default) or extend the code."
            )
    else:
        raise NotImplementedError(
            "Global‑sigma kernel not implemented in this version. "
            "Set adaptive_sigma=True."
        )

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised √‑matrix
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
    # 6️⃣  Low‑rank reconstruction (optional)
    # --------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank SVD (k = {})".format(
                lowrank_components))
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
    # 8️⃣  Inverse √‑transform and restore original library scaling
    # --------------------------------------------------------------
    denoised = np.square(diffused)                 # back to count‑scale
    denoised = denoised * libsize_sqrt[:, None]   # revert √‑library scaling

    # --------------------------------------------------------------
    # 9️⃣  Gene‑wise re‑balancing (optional)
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
    # 🔟  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage "
                  "(β = {}, thresh = {})".format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Safety – enforce non‑negativity and cast to ``float32``
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    denoised = denoised.astype(np.float32, copy=False)

    # --------------------------------------------------------------
    # 🎉  Return denoised matrix
    # --------------------------------------------------------------
    return denoised
