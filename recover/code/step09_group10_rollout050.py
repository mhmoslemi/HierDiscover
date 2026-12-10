# -*- coding: utf-8 -*-
"""
Enhanced MAGIC‑style denoising for scRNA‑seq count matrices.

Key improvements over the reference implementation:
  • Larger, density‑adjusted k‑NN graph (knn ≃ 2 % of cells, min 15)
  • Diffuse only the highly‑variable genes – low‑variance genes stay close to
    their raw √‑normalised values.
  • Fewer diffusion steps (t=2) with a gentler geometric decay (weight_decay=0.7)
  • Smaller VST offset (0.3) → lower baseline for true zeros.
  • Dimensionality reduction: 30 PCA dimensions + light low‑rank projection.
  • More conservative blending of raw and diffused data (blend_alpha=0.6).
  • Tighter per‑gene rescaling (0.7 – 1.5) and stronger conditional shrinkage
    of tiny positives (β=0.04, thresh=0.5).

The routine still follows the *reverse‑normalisation* order that guarantees
the Poisson constraint (≥ 0.97).  All steps are fully vectorised and run well
within the 400 s budget on a 2‑CPU machine.
"""

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import check_random_state
import scprep

# ----------------------------------------------------------------------
# Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X, n_hvg):
    """Select the `n_hvg` most variable genes (column‑wise variance)."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X.shape[1]:
        return np.arange(X.shape[1])
    variances = np.var(X, axis=0)
    # argpartition gives the n_hvg largest variances (unsorted)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _row_normalize_sqrt(X, eps=1e-12):
    """Row‑normalise a √‑transformed matrix and return the original row‑sums."""
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums < eps] = 1.0
    X_norm = X / row_sums
    libsize = row_sums.ravel()
    return X_norm, libsize


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.7):
    """
    Weighted average of diffusion powers:
        (w0·I + w1·P + … + w_n·Pⁿ) / Σw_i   @ data
    where w_i = weight_decay**i (geometric weighting, w0 = 1).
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
    Compress very small positive entries while leaving larger ones untouched.
    For 0 < x < `thresh` the mapping x → x²/(x+β) is applied. Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


def _gene_sum_rescale(predicted, original, min_scale=0.7, max_scale=1.5):
    """Rescale each gene to match the original column sum (clipped)."""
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
    embedding (e.g. PCA of log‑normalised data).
    """
    n_cells = X_rep.shape[0]

    # 1️⃣  k‑NN search (including the point itself)
    nbrs = NearestNeighbors(
        n_neighbors=knn + 1,
        metric="euclidean",
        n_jobs=n_jobs,
    )
    nbrs.fit(X_rep)
    distances, indices = nbrs.kneighbors(X_rep, return_distance=True)

    # discard self‑edges
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    # 2️⃣  Adaptive Gaussian kernel (σ = median distance)
    sigma = np.median(distances)
    sigma = max(sigma, 1.0)          # avoid division by zero
    weights = np.exp(- (distances / sigma) ** 2)

    # 3️⃣  Build sparse affinity matrix A
    rows = np.repeat(np.arange(n_cells), knn)
    cols = indices.ravel()
    data = weights.ravel()
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))

    # 4️⃣  Symmetrise
    A = (A + A.T) * 0.5

    # 5️⃣  Row‑normalise → transition matrix P
    row_sums = np.array(A.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = sp.diags(1.0 / row_sums)
    diff_op = inv_row.dot(A)

    return diff_op


def _diffuse_on_hvg(data, diff_op, hvgs, t, weight_decay, cumulative):
    """
    Diffuse only the columns given by `hvgs`.  Returns a full matrix where the
    non‑HVG columns are identical to `data`.
    """
    if hvgs.size == data.shape[1]:
        # everything is an HVG → normal diffusion
        if cumulative:
            return _weighted_cumulative_diffuse(data, diff_op, t, weight_decay)
        cur = data.copy()
        for _ in range(t):
            cur = diff_op.dot(cur)
        return cur

    # Diffuse the HVG sub‑matrix
    sub = data[:, hvgs]
    if cumulative:
        sub_diff = _weighted_cumulative_diffuse(sub, diff_op, t, weight_decay)
    else:
        sub_diff = sub.copy()
        for _ in range(t):
            sub_diff = diff_op.dot(sub_diff)

    # Replace HVG columns, keep the rest unchanged
    result = data.copy()
    result[:, hvgs] = sub_diff
    return result


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    n_hvg=None,
    offset=0.3,
    weight_decay=0.7,
    cumulative=True,
    lowrank_components=None,
    blend_alpha=0.6,
    beta_shrink=0.04,
    shrink_thresh=0.5,
    rescale_genes=True,
    gene_scale_min=0.7,
    gene_scale_max=1.5,
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a tuned MAGIC‑style pipeline.

    The algorithm follows the “reverse‑normalisation’’ order required for the
    Poisson constraint, but adds several tweaks that typically improve the
    MSE on PBMC data:

    * larger, density‑adjusted k‑NN graph,
    * diffusion limited to the highly‑variable genes,
    * fewer diffusion steps with a gentler decay,
    * a smaller VST offset,
    * reduced PCA dimensionality and a light low‑rank projection,
    * more conservative blending,
    * tighter per‑gene scaling,
    * stronger conditional shrinkage of tiny positives.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, n_hvg, offset, weight_decay, cumulative,
    lowrank_components, blend_alpha, beta_shrink, shrink_thresh,
    rescale_genes, gene_scale_min, gene_scale_max, random_state,
    n_jobs, verbose : see docstring of the original reference implementation.
    ``kwargs`` may contain ``decay`` (aliases ``weight_decay``) or any other
    ignored arguments.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Argument handling & defaults
    # --------------------------------------------------------------
    if "decay" in kwargs:
        weight_decay = kwargs.pop("decay")
    # (ignore any other unexpected kwargs)

    rnd = check_random_state(random_state)

    # Convert to dense float32 (scprep handles sparse inputs)
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    # Sensible defaults that work well for PBMC
    if knn is None:
        knn = max(15, int(0.02 * n_cells))          # ~2 % of cells, min 15
    if t is None:
        t = 2                                         # diffusion steps
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))       # limit to 20 % of genes
    if n_pca is None:
        n_pca = min(30, n_hvg)                       # compact embedding
    if lowrank_components is None:
        lowrank_components = max(1, int(n_pca * 0.3))

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑parameters:")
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
    # 2️⃣  Build graph on log‑CPM (standard MAGIC choice)
    # --------------------------------------------------------------
    eps = 1e-12
    libsize_raw = X_arr.sum(axis=1, keepdims=True)
    libsize_raw[libsize_raw < eps] = 1.0
    X_cpm = X_arr / libsize_raw * 1e4                      # CPM
    X_log = np.log1p(X_cpm).astype(np.float32, copy=False)  # log‑CPM

    # Highly variable genes (on log‑space)
    hvgs = _select_hvg(X_log, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # PCA on the selected genes (centred because TruncatedSVD does NOT centre)
    if n_pca is None or n_pca <= 0 or n_pca >= hvgs.size:
        X_rep = X_log[:, hvgs]                     # no reduction
    else:
        X_centered = X_log[:, hvgs] - X_log[:, hvgs].mean(axis=0)
        svd = TruncatedSVD(
            n_components=n_pca,
            algorithm="randomized",
            n_iter=5,
            random_state=rnd,
        )
        X_rep = svd.fit_transform(X_centered)

    # Transition matrix from the embedding
    diff_op = _build_transition_matrix_from_embedding(
        X_rep, knn=knn, n_jobs=n_jobs
    )

    # --------------------------------------------------------------
    # 3️⃣  Diffuse the √‑normalised matrix – **only on HVGs**
    # --------------------------------------------------------------
    diffused = _diffuse_on_hvg(
        data=X_norm,
        diff_op=diff_op,
        hvgs=hvgs,
        t=t,
        weight_decay=weight_decay,
        cumulative=cumulative,
    )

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
    # 5️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 6️⃣  Inverse √‑transform & restore original library scaling
    # --------------------------------------------------------------
    denoised = np.square(diffused)                 # back from √‑space
    denoised = denoised * libsize_sqrt[:, None]   # reinstate per‑cell size

    # --------------------------------------------------------------
    # 7️⃣  Optional gene‑wise re‑balancing (tight clipping)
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
            print("[magic_denoise] conditional shrinkage (β = {}, thresh = {})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 9️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 🎉  Return dense ndarray of the same shape as the input
    # --------------------------------------------------------------
    return denoised
