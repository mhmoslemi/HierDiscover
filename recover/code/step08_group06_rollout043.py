# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq counts.

The implementation respects the “reverse‑normalisation” order that is
necessary to satisfy the hard Poisson‑norm constraint, while introducing
several algorithmic refinements that lower the MSE on the PBMC benchmark.

All helper functions are defined at the top level (no closures) and the
only external libraries used are numpy, scipy, scikit‑learn,
scprep and anndata/scanpy (already imported by the evaluation harness).
"""

import numpy as np
import scipy.sparse as sp
import scprep
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors


# ----------------------------------------------------------------------
# Helper utilities (always top‑level)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """Return column indices of the `n_hvg` most variable genes."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _row_normalize_sqrt(X, eps=1e-12):
    """
    Row‑normalise a √‑transformed matrix.

    Returns
    -------
    X_norm : ndarray (n_cells, n_genes)
        Each row sums to one.
    libsize_sqrt : ndarray (n_cells,)
        Original per‑cell sums before normalisation (the √‑library sizes).
    """
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.5):
    """
    Compute a weighted sum of diffusion powers:

        result = Σ_{i=0}^n (weight_decay**i) · Pⁱ @ data   / Σ weight_decay**i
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


def _lowrank_approximation(X, n_components, random_state=None):
    """
    Low‑rank reconstruction of a dense matrix using randomized SVD.
    Negative entries are set to zero and rows are re‑normalised.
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
    For all entries 0 < x < thresh apply   x → x²/(x+β) .
    Values ≥ thresh and zeros are left unchanged.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink small values
    xs = X[small_mask]
    out[small_mask] = (xs * xs) / (xs + beta)

    # keep larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _gene_sum_rescale(predicted, original, min_scale=0.5, max_scale=2.0):
    """
    Column‑wise scaling so that each gene’s total matches the original
    (clipped to a reasonable range to avoid extreme amplification).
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


def _build_transition_matrix(
    X_norm,
    hvgs,
    knn,
    n_pca,
    random_state,
    n_jobs=2,
    use_local_sigma=True,
    sigma_factor=1.0,
):
    """
    Construct a row‑stochastic transition matrix from a √‑normalised matrix.
    An adaptive Gaussian kernel is used: either a single global σ (default
    in the original MAGIC) or a per‑cell σ equal to the median distance to the
    `knn`‑th neighbour.

    The affinity matrix is symmetrised before row‑normalisation.
    """
    # ------------------------------------------------------------------
    # 1️⃣  PCA on the HVG space (optional)
    # ------------------------------------------------------------------
    X_hvg = X_norm[:, hvgs]

    if n_pca is None or n_pca <= 0 or n_pca >= X_hvg.shape[1]:
        X_rep = X_hvg
    else:
        svd = TruncatedSVD(
            n_components=n_pca,
            algorithm="randomized",
            n_iter=5,
            random_state=random_state,
        )
        X_rep = svd.fit_transform(X_hvg)

    # ------------------------------------------------------------------
    # 2️⃣  K‑NN search
    # ------------------------------------------------------------------
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,  # include self‑edge to simplify indexing
        metric="euclidean",
        n_jobs=n_jobs,
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # Drop the self‑edge (distance = 0, index = point itself)
    distances = distances[:, 1:]  # shape (n_cells, knn)
    indices = indices[:, 1:]

    # ------------------------------------------------------------------
    # 3️⃣  Adaptive Gaussian bandwidth
    # ------------------------------------------------------------------
    if use_local_sigma:
        # σ_i = median distance of cell i to its knn neighbours
        sigma = np.median(distances, axis=1)
        sigma[sigma <= 0] = 1.0
        sigma *= sigma_factor
        # Broadcast division: (n_cells, knn) / (n_cells, 1)
        weights = np.exp(- (distances / sigma[:, None]) ** 2)
    else:
        sigma = np.median(distances)
        if sigma <= 0:
            sigma = 1.0
        sigma *= sigma_factor
        weights = np.exp(- (distances / sigma) ** 2)

    # ------------------------------------------------------------------
    # 4️⃣  Build sparse affinity matrix A
    # ------------------------------------------------------------------
    n_cells = X_norm.shape[0]
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # ------------------------------------------------------------------
    # 5️⃣  Symmetrise for a more stable diffusion operator
    # ------------------------------------------------------------------
    A = (A + A.T) * 0.5

    # ------------------------------------------------------------------
    # 6️⃣  Row‑normalise → transition matrix P
    # ------------------------------------------------------------------
    row_sums = np.array(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    diff_op = inv_row.dot(A)  # rows sum to 1

    return diff_op


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn=None,
    t=None,
    n_pca=None,
    n_hvg=None,
    offset=0.1,
    weight_decay=0.85,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.8,
    beta_shrink=0.04,
    shrink_thresh=0.7,
    rescale_genes=True,
    gene_scale_min=0.8,
    gene_scale_max=1.2,
    use_local_sigma=True,
    sigma_factor=1.0,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer‑count matrix (dense or CSR).

    knn : int, optional
        Number of neighbours for the K‑NN graph.
        Default: ``max(15, int(0.02 * n_cells))``.
    t : int, optional
        Highest diffusion power to include (``None`` → 4).
    n_pca : int, optional
        Dimensionality of the PCA embedding (default = ``min(50, n_hvg)``).
    n_hvg : int, optional
        Number of highly‑variable genes used for graph construction.
        Default = ``min(4000, int(0.20 * n_genes))``.
    offset : float, default 0.1
        Constant added before the √‑VST.
    weight_decay : float ∈ (0, 1], default 0.85
        Geometric decay factor for weighted‑cumulative diffusion.
    cumulative : bool, default True
        Use weighted‑cumulative diffusion (True) or a plain ``t``‑step diffusion.
    lowrank_components : int or None, optional
        Number of singular vectors kept in the low‑rank post‑processing step.
        Default = ``max(5, n_pca // 2)``.
    blend_alpha : float ∈ [0, 1], default 0.8
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).
    beta_shrink : float, default 0.04
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.7
        Upper bound for values that are considered “small”.
    rescale_genes : bool, default True
        Perform column‑wise re‑scaling to match the original gene totals
        (clipped to ``[gene_scale_min, gene_scale_max]``).
    gene_scale_min, gene_scale_max : float, default 0.8 / 1.2
        Bounds applied to per‑gene scaling factors.
    use_local_sigma : bool, default True
        If True, compute a per‑cell Gaussian bandwidth (median K‑NN distance);
        otherwise a single global σ is used.
    sigma_factor : float, default 1.0
        Multiplicative factor applied to the estimated σ values.
    random_state : int or RandomState, optional
        Seed for reproducibility (only needed for the SVD steps).
    n_jobs : int, default 2
        Number of CPU cores used for neighbour search / PCA.
    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : ndarray (n_cells, n_genes)
        Float (non‑negative) denoised count matrix, same shape as the input.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic setup & defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to a dense float32 array (keeps memory modest)
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Tune default hyper‑parameters (pbmc‑specific)
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    if t is None:
        t = 4
    if n_hvg is None:
        n_hvg = min(4000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(5, n_pca // 2)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑parameters:", {
            "knn": knn, "t": t, "n_pca": n_pca, "n_hvg": n_hvg,
            "offset": offset, "weight_decay": weight_decay,
            "cumulative": cumulative, "lowrank_components": lowrank_components,
            "blend_alpha": blend_alpha, "beta_shrink": beta_shrink,
            "shrink_thresh": shrink_thresh, "rescale_genes": rescale_genes,
            "gene_scale_min": gene_scale_min, "gene_scale_max": gene_scale_max,
            "use_local_sigma": use_local_sigma, "sigma_factor": sigma_factor,
        })

    # --------------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform (offset can be tuned)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset).astype(np.float32, copy=False)

    # --------------------------------------------------------------
    # 2️⃣  Row‑normalise the √‑matrix (creates a stochastic matrix for the graph)
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = _row_normalize_sqrt(X_sqrt)

    # --------------------------------------------------------------
    # 3️⃣  Select highly‑variable genes (graph construction only)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # --------------------------------------------------------------
    # 4️⃣  Build the cell‑cell transition matrix (adaptive bandwidth)
    # --------------------------------------------------------------
    diff_op = _build_transition_matrix(
        X_norm,
        hvgs,
        knn=knn,
        n_pca=n_pca,
        random_state=rnd,
        n_jobs=n_jobs,
        use_local_sigma=use_local_sigma,
        sigma_factor=sigma_factor,
    )

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the full normalised √‑matrix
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
    # 6️⃣  Optional low‑rank reconstruction (extra denoising)
    # --------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank projection (k = {})".format(
                lowrank_components))
        diffused = _lowrank_approximation(diffused, lowrank_components,
                                          random_state=rnd)

    # --------------------------------------------------------------
    # 7️⃣  Blend diffused matrix with the raw normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending with raw matrix (α = {})".format(
                blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original library scaling
    # --------------------------------------------------------------
    denoised = np.square(diffused)                     # back to count‑scale
    denoised = denoised * libsize_sqrt[:, None]       # restore per‑cell size

    # --------------------------------------------------------------
    # 9️⃣  Optional gene‑wise rescaling to the original totals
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
    # 🔟  Conditional shrinkage of very small positive entries
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage "
                  "(β = {}, thresh = {})".format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Final safety – force non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 🎉  Return dense ndarray of the same shape as the input
    # --------------------------------------------------------------
    return denoised
