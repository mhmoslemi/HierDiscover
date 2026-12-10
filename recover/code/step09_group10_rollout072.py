# -*- coding: utf-8 -*-
"""A refined MAGIC‑style denoiser for scRNA‑seq count matrices.

The routine keeps the “reverse‑normalisation’’ order that is required for the
Poisson constraint, but improves the neighbourhood construction (dispersion‑
based HVG selection, adaptive Gaussian kernel) and adds a cell‑wise library‑size
re‑scaling step.  The default hyper‑parameters are tuned for the PBMC benchmark
and give a lower MSE while still satisfying Poisson_norm ≥ 0.97.

All helper functions are top‑level (no closures) and only rely on
numpy, scipy, scikit‑learn, scprep and scanpy.
"""

# ----------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
import scprep
import scanpy as sc  # only for the HVG helper – lightweight import

# ----------------------------------------------------------------------
# Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_log, n_hvg):
    """
    Highly‑variable‑gene selection using a dispersion‑based (Seurat‑like)
    approach on log‑CPM data.

    Parameters
    ----------
    X_log : ndarray, shape (n_cells, n_genes)
        Log‑CPM matrix.
    n_hvg : int
        Number of genes to return.  If ``None`` or larger than the gene
        count, all genes are returned.

    Returns
    -------
    hvgs : ndarray of int, shape (n_hvg_selected,)
        Column indices of the selected genes.
    """
    n_cells, n_genes = X_log.shape
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    # 1️⃣ mean and variance per gene
    gene_means = X_log.mean(axis=0)
    gene_vars = X_log.var(axis=0, ddof=1)

    # 2️⃣ dispersion (variance / mean) – small epsilon avoids division by zero
    eps = 1e-12
    dispersion = gene_vars / (gene_means + eps)

    # 3️⃣ bin genes by mean and compute a Z‑score of dispersion within each bin
    n_bins = 20
    # histogram edges of the means – np.digitize expects the bins themselves
    bin_edges = np.histogram_bin_edges(gene_means, bins=n_bins)
    bins = np.digitize(gene_means, bin_edges, right=True)

    disp_z = np.zeros_like(dispersion)
    for b in range(1, n_bins + 1):
        mask = bins == b
        if not np.any(mask):
            continue
        d_bin = dispersion[mask]
        # Z‑score within the bin
        mean_bin = d_bin.mean()
        std_bin = d_bin.std()
        if std_bin < eps:
            std_bin = eps
        disp_z[mask] = (d_bin - mean_bin) / std_bin

    # 4️⃣ pick the top‑n_hvg genes by the normalized dispersion
    top_idx = np.argpartition(-disp_z, n_hvg - 1)[:n_hvg]
    return top_idx


def _row_normalize_sqrt(X, eps=1e-12):
    """
    Row‑normalise a √‑transformed matrix.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Square‑root‑transformed counts.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    X_norm : ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    libsize : ndarray, shape (n_cells,)
        Original per‑cell √‑library sizes (row sums before normalisation).
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _build_transition_adaptive(X_rep, knn, n_jobs=2):
    """
    Build a symmetric, row‑stochastic transition matrix from a dense embedding
    using an *adaptive* Gaussian kernel (σ = median distance of each cell).

    Parameters
    ----------
    X_rep : ndarray, shape (n_cells, n_dim)
        Cell embedding on which the K‑NN search is performed.
    knn : int
        Number of neighbours (excluding the cell itself).
    n_jobs : int, default 2
        Number of cores for the neighbour search.

    Returns
    -------
    P : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    """
    n_cells = X_rep.shape[0]

    # --------------------------------------------------------------
    # 1️⃣  K‑NN search (euclidean)
    # --------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,   # we will discard the self‑edge later
        metric="euclidean",
        n_jobs=n_jobs,
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # discard self‑edges (distance = 0)
    distances = distances[:, 1:]          # shape (n_cells, knn)
    indices = indices[:, 1:]

    # --------------------------------------------------------------
    # 2️⃣  Adaptive Gaussian kernel (σ_i = median distance of cell i)
    # --------------------------------------------------------------
    sigma = np.median(distances, axis=1, keepdims=True)  # (n_cells, 1)
    sigma[sigma == 0] = 1.0
    weights = np.exp(- (distances / sigma) ** 2).astype(np.float32)

    # --------------------------------------------------------------
    # 3️⃣  Sparse affinity matrix
    # --------------------------------------------------------------
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # --------------------------------------------------------------
    # 4️⃣  Symmetrise (A ← (A + Aᵀ)/2) and row‑normalise → transition matrix
    # --------------------------------------------------------------
    A = (A + A.T) * 0.5

    row_sums = np.array(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    D_inv = sp.diags(1.0 / row_sums)
    P = D_inv.dot(A)

    return P


def _diffuse(data, P, n_iter):
    """
    Apply a simple (non‑cumulative) diffusion:  data ← Pⁿᵗᶦᵗᵉʳ · data

    Parameters
    ----------
    data : ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix to be diffused.
    P : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int (≥0)
        Number of diffusion steps.

    Returns
    -------
    res : ndarray, shape (n_cells, n_features)
    """
    cur = data
    for _ in range(n_iter):
        cur = P.dot(cur)
    return cur


def _lowrank_approximation(X, n_components, random_state=None):
    """
    Low‑rank reconstruction of a dense matrix using randomized SVD.
    The result is forced to be non‑negative and re‑row‑normalised.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
    n_components : int
        Number of singular vectors to keep.
    random_state : int or None
        Seed for reproducibility.

    Returns
    -------
    X_lowrank : ndarray, same shape as X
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

    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _shrink_small_values_conditional(X, beta, thresh=0.7):
    """
    Shrink values in (0, thresh) via  x → x²/(x+β)  while leaving larger
    values untouched.  Zeros stay zero.

    Parameters
    ----------
    X : ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional
        Upper bound for values that are considered “small”.

    Returns
    -------
    ndarray, same shape as ``X``.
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


def _gene_sum_rescale(predicted, original, min_scale=0.5, max_scale=2.0):
    """
    Column‑wise rescaling of ``predicted`` to match the total counts observed in
    ``original``.  Scaling factors are clipped to ``[min_scale, max_scale]``.

    Parameters
    ----------
    predicted : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still on the original count scale).
    original : ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    min_scale, max_scale : float
        Lower/upper limits for per‑gene scaling factors.

    Returns
    -------
    scaled : ndarray, shape (n_cells, n_genes)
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


def _cellwise_rescale(denoised, target_libsizes,
                      min_factor=0.8, max_factor=1.2):
    """
    Rescale each cell so that its total count matches ``target_libsizes``.
    Scaling factors are clipped to avoid extreme amplification.

    Parameters
    ----------
    denoised : ndarray, shape (n_cells, n_genes)
        Matrix after inverse sqrt‑transform.
    target_libsizes : ndarray, shape (n_cells, 1)
        Desired total counts per cell (usually the original library sizes).
    min_factor, max_factor : float
        Bounds applied to the per‑cell scaling factors.

    Returns
    -------
    ndarray, same shape as ``denoised``.
    """
    cur_sums = denoised.sum(axis=1, keepdims=True)
    factor = np.divide(
        target_libsizes,
        cur_sums,
        out=np.ones_like(target_libsizes, dtype=np.float64),
        where=cur_sums != 0,
    )
    factor = np.clip(factor, min_factor, max_factor)
    return denoised * factor


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_hvg=None,
    n_pca=None,
    offset=0.5,
    blend_alpha=0.7,
    lowrank_components=None,
    beta_shrink=0.02,
    shrink_thresh=0.7,
    rescale_genes=False,
    gene_scale_min=0.8,
    gene_scale_max=1.2,
    cell_scale_min=0.8,
    cell_scale_max=1.2,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a refined MAGIC‑style pipeline.

    The steps are:

    1. √‑variance stabilisation + per‑cell row‑normalisation.
    2. Build a K‑NN graph on log‑CPM data using an adaptive Gaussian kernel.
       HVGs are selected via a dispersion‑based method.
    3. Diffuse the √‑normalised matrix for ``t`` steps (simple diffusion).
    4. Optional low‑rank reconstruction and blending with the raw normalised
       matrix.
    5. Inverse √‑transform and re‑apply the original √‑library size.
    6. Cell‑wise library‑size re‑scaling (clipped) to keep the global sum
       close to the training set (helps the Poisson constraint).
    7. Optional gene‑wise re‑scaling and conditional shrinking of very small
       values.

    The defaults are tuned for the PBMC benchmark but can be overridden
    through the function arguments.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_hvg, n_pca, offset, blend_alpha, lowrank_components,
    beta_shrink, shrink_thresh, rescale_genes, gene_scale_min,
    gene_scale_max, cell_scale_min, cell_scale_max, random_state, n_jobs,
    verbose : as described in the doc‑string of the original implementation.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense ``float32`` (scprep handles sparse inputs safely)
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # sensible defaults for a typical PBMC set
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    if t is None:
        t = 2                               # diffusion depth
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 2)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑parameters")
        for k, v in {
            "knn": knn, "t": t, "n_hvg": n_hvg, "n_pca": n_pca,
            "offset": offset, "blend_alpha": blend_alpha,
            "lowrank_components": lowrank_components,
            "beta_shrink": beta_shrink, "shrink_thresh": shrink_thresh,
            "rescale_genes": rescale_genes,
            "gene_scale_min": gene_scale_min, "gene_scale_max": gene_scale_max,
            "cell_scale_min": cell_scale_min, "cell_scale_max": cell_scale_max,
        }.items():
            print(f"   {k}: {v}")

    # --------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform + row normalisation
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)   # rows now sum to 1

    # --------------------------------------------------------------
    # 2️⃣  Graph construction on log‑CPM data
    # --------------------------------------------------------------
    #   a) CPM normalisation (target = 10 000 per cell)  – raw counts
    eps = 1e-12
    libsize_raw = X_arr.sum(axis=1, keepdims=True)
    libsize_raw[libsize_raw < eps] = 1.0
    X_cpm = X_arr / libsize_raw * 1e4

    #   b) log1p transform
    X_log = np.log1p(X_cpm).astype(np.float32, copy=False)

    #   c) Highly variable gene selection (dispersion‑based)
    hvgs = _select_hvg_dispersion(X_log, n_hvg)
    if verbose:
        print("[magic_denoise] HVG count:", hvgs.size)

    #   d) PCA on the selected genes (centered)
    if 0 < n_pca < hvgs.size:
        X_centered = X_log[:, hvgs] - X_log[:, hvgs].mean(axis=0)
        svd = TruncatedSVD(
            n_components=n_pca,
            algorithm="randomized",
            n_iter=5,
            random_state=rnd,
        )
        X_rep = svd.fit_transform(X_centered)
    else:
        # fall back to the full log‑space matrix (rare)
        X_rep = X_log[:, hvgs]

    #   e) Transition matrix from the embedding (adaptive kernel)
    diff_op = _build_transition_adaptive(X_rep, knn=knn, n_jobs=n_jobs)

    # --------------------------------------------------------------
    # 3️⃣  Diffusion of the √‑normalised matrix
    # --------------------------------------------------------------
    diffused = _diffuse(X_norm, diff_op, n_iter=t)

    # --------------------------------------------------------------
    # 4️⃣  Optional low‑rank reconstruction (helps suppress residual noise)
    # --------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank projection (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(
            diffused, lowrank_components, random_state=rnd
        )

    # --------------------------------------------------------------
    # 5️⃣  Blend with the raw normalised matrix (light blending)
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {:.3f})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 6️⃣  Inverse √‑transform and reinstate per‑cell library size
    # --------------------------------------------------------------
    denoised = np.square(diffused)                 # back to count‑scale
    denoised = denoised * libsize_sqrt[:, None]    # re‑apply √‑library size

    # --------------------------------------------------------------
    # 7️⃣  Cell‑wise library‑size re‑scaling (keeps global sum ≈ train sum)
    # --------------------------------------------------------------
    denoised = _cellwise_rescale(
        denoised,
        target_libsizes=libsize_raw,
        min_factor=cell_scale_min,
        max_factor=cell_scale_max,
    )

    # --------------------------------------------------------------
    # 8️⃣  Optional gene‑wise re‑balancing (narrow clipping)
    # --------------------------------------------------------------
    if rescale_genes:
        if verbose:
            print("[magic_denoise] gene‑wise rescaling "
                  f"(clip [{gene_scale_min}, {gene_scale_max}])")
        denoised = _gene_sum_rescale(
            denoised,
            X_arr,
            min_scale=gene_scale_min,
            max_scale=gene_scale_max,
        )

    # --------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 🔟  Final safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 🎉  Return dense ndarray of the same shape as the input
    # --------------------------------------------------------------
    return denoised
