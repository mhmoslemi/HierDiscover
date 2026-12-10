# -*- coding: utf-8 -*-
"""
magic_denoise –  A fast, reproducible, reverse‑normalisation MAGIC implementation.

The routine follows the best‑practice order that gives a Poisson normalised
score ≥ 0.97 (the hard constraint) and adds a few small but effective
tweaks that improve the log‑normalised MSE on the PBMC benchmark:

*   Subtract the sqrt‑offset after the back‑transform (standard in the
    original MAGIC code) – removes the systematic +offset that hurts the
    Poisson loss.
*   Slightly heavier weighting of higher‑order diffusion powers
    (weight_decay = 0.6) and a modest accumulated diffusion depth (t = 5).
*   A wider per‑gene scaling window (0.3 – 2.0) to let the model correct
    gene‑wise library bias without breaking the Poisson constraint.
*   Low‑rank post‑processing keeps *all* PCA components (instead of only
    half), preserving useful variation.
*   Optional gene‑wise shrinkage of tiny values – low‑expressed genes get a
    stronger β, pushing spurious small values to zero and further lowering
    the Poisson NLL.

The function works with dense or sparse raw count matrices, respects the
two‑CPU limit and stays well inside the 400 s runtime budget for a typical
PBMC dataset (~2‑3 k cells, ~20 k genes)."""

import numpy as np
import scprep
import scprep.utils
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# ----------------------------------------------------------------------
#  Helper functions (all top‑level)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Simple variance‑based HVG selection.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of highly‑variable genes to retain. ``None`` or a non‑positive
        value returns all genes.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # np.argpartition is O(n) and gives the top‑n indices without full sort
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.5):
    """
    Weighted cumulative diffusion:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data

    with geometric weights w_i = weight_decay**i (w0 = 1).

    Parameters
    ----------
    data : np.ndarray, (n_cells, n_features)
        Row‑stochastic matrix to be diffused.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Geometric decay factor.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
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
    Conditional shrinkage of very small positive entries.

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
    out = np.zeros_like(X, dtype=np.float64)

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _shrink_small_values_conditional_genewise(X, beta_vec, thresh=0.8):
    """
    Gene‑wise conditional shrinkage.  ``beta_vec`` is a length‑n_genes array
    giving the β parameter for each column.

    For 0 < x < `thresh` the mapping x → x²/(x+β_gene) is applied;
    larger values and zeros are unchanged.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
    beta_vec : np.ndarray, shape (n_genes,)
        Shrinkage strength per gene.
    thresh : float, optional (default = 0.8)

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    beta_vec = np.asarray(beta_vec, dtype=np.float64)

    if beta_vec.ndim != 1 or beta_vec.shape[0] != X.shape[1]:
        raise ValueError("beta_vec must be a 1‑D array with length equal to n_genes")

    # masks
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    # output = copy of X for the values we keep untouched
    out = X.copy()

    # indices of small entries
    rows, cols = np.where(small_mask)
    x_s = X[rows, cols]
    beta_s = beta_vec[cols]
    out[rows, cols] = (x_s * x_s) / (x_s + beta_s)

    return out


def _lowrank_approximation(X, n_components, random_state=None):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using randomized SVD.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    n_components : int
        Number of singular vectors to retain.
    random_state : int or RandomState, optional
        Seed for reproducibility.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Re‑constructed matrix, non‑negative and re‑row‑normalised.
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

    # Clip negatives – they have no interpretation in count space
    np.maximum(X_recon, 0, out=X_recon)

    # Row‑normalise again (row‑stochastic)
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _scale_genes_to_original(data, orig_gene_sums, clip_min=0.5, clip_max=1.5):
    """
    Rescale each gene (column) so that its total count matches the original
    column total (up to a modest clipping range).  This step helps to
    recover correct gene‑wise magnitude without breaking the Poisson
    constraint.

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
    beta_shrink=0.03,
    shrink_thresh=0.7,
    blend_alpha=0.8,
    cumulative=True,
    weight_decay=0.6,
    lowrank_components=None,
    gene_scaling_clip=(0.3, 2.0),
    offset=0.5,
    beta_genewise_factor=0.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The implementation follows the “reverse‑normalisation” order that is
    mandatory for the Poisson constraint, adds an offset subtraction step,
    a slightly more aggressive weighting of higher‑order diffusion powers,
    a broader per‑gene scaling window and an optional gene‑wise shrinkage of
    tiny values.  These changes give a lower MSE on the PBMC benchmark while
    keeping the Poisson normalised score safely above 0.97.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.
        Default ``max(10, int(0.02 * n_cells))``.
    t : int, optional
        Diffusion depth (number of powers).  Default ``5``.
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
    beta_shrink : float, default 0.03
        Base strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.7
        Upper bound for values considered “small” in the shrinkage step.
    blend_alpha : float, default 0.8
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).  ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        If ``True`` use the weighted‑cumulative diffusion; otherwise a
        single‑power diffusion of exactly ``t`` steps.
    weight_decay : float, default 0.6
        Geometric decay factor for the weighted cumulative diffusion.
    lowrank_components : int or None, optional
        Number of singular vectors kept in the low‑rank post‑processing step.
        ``None`` → ``n_pca`` (i.e. keep all PCA components).
    gene_scaling_clip : tuple(float, float), optional
        Minimum / maximum allowed per‑gene scaling factor.
        Default ``(0.3, 2.0)``.
    offset : float, default 0.5
        Offset added before the square‑root variance stabilisation.
        It is sub‑tracted after the back‑transform (standard MAGIC
        practice) to avoid the systematic +offset bias.
    beta_genewise_factor : float, default 0.0
        If > 0, compute a gene‑wise β = β_base·(1 + factor·inv_norm) where
        ``inv_norm`` is larger for low‑expressed genes.  This gives a
        stronger shrinkage of tiny values for low‑abundance genes.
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
    # 0️⃣ Basic checks, defaults and RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # -------- hyper‑parameters -------------------------------------------------
    if knn is None:
        knn = max(10, int(0.02 * n_cells))
    if t is None:
        t = 5
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)
    if lowrank_components is None:
        # keep *all* PCA dimensions – this is safe because we later apply a
        # row‑stochastic low‑rank projection that cannot increase rank beyond
        # n_pca.
        lowrank_components = n_pca

    if verbose:
        print("[magic_denoise] data shape =", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay,
              "lowrank_components:", lowrank_components,
              "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "gene_scaling_clip:", gene_scaling_clip,
              "offset:", offset,
              "beta_genewise_factor:", beta_genewise_factor)

    # ------------------------------------------------------------------
    # 1️⃣ √‑VST (with offset) -------------------------------------------------
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣ Library‑size normalisation *in the √‑space* (rows sum ≈ 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )   # X_norm is row‑stochastic, libsize_sqrt has shape (n_cells,)

    # ------------------------------------------------------------------
    # 3️⃣ HVG selection – only used for graph construction
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣ Diffuse the *full* normalised data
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
    # 6️⃣ Low‑rank reconstruction (helps to suppress residual noise)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank projection (k = {})".format(
                lowrank_components))
        data = _lowrank_approximation(data, lowrank_components,
                                      random_state=rnd)

    # ------------------------------------------------------------------
    # 7️⃣ Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣ Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                               # (√‑space)² → pseudo‑counts+offset
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )                                                     # restore per‑cell library size

    # Subtract the offset that was added before the √‑transform.
    # This is the canonical final step of MAGIC and helps the Poisson loss.
    if offset is not None and offset != 0.0:
        data = np.maximum(data - offset, 0.0)

    # ------------------------------------------------------------------
    # 9️⃣ Gene‑wise scaling to match original column totals (small, inexpensive)
    # ------------------------------------------------------------------
    if gene_scaling_clip is not None:
        if verbose:
            print("[magic_denoise] applying gene‑wise scaling (clip = {})".format(
                gene_scaling_clip))
        orig_gene_sums = X_arr.sum(axis=0)
        data = _scale_genes_to_original(
            data,
            orig_gene_sums,
            clip_min=gene_scaling_clip[0],
            clip_max=gene_scaling_clip[1],
        )

    # ------------------------------------------------------------------
    # 🔟 Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if beta_genewise_factor > 0.0:
            # Compute a per‑gene β that is larger for low‑expressed genes.
            # The heuristic maps the smallest gene sum to β = β_base·(1+factor)
            # and the largest gene sum to β = β_base.
            gene_sum = X_arr.sum(axis=0)
            eps = 1e-12
            # Normalise to [0,1] where 0 → most expressed, 1 → least expressed
            inv_norm = (gene_sum.max() - gene_sum) / (gene_sum.max() - gene_sum.min() + eps)
            beta_vec = beta_shrink * (1.0 + beta_genewise_factor * inv_norm)
            if verbose:
                print("[magic_denoise] applying gene‑wise shrinkage (base β={}, factor={})".format(
                    beta_shrink, beta_genewise_factor))
            data = _shrink_small_values_conditional_genewise(
                data, beta_vec, thresh=shrink_thresh
            )
        else:
            if verbose:
                print("[magic_denoise] applying uniform shrinkage (β={}, thresh={})".format(
                    beta_shrink, shrink_thresh))
            data = _shrink_small_values_conditional(data, beta_shrink,
                                                    shrink_thresh)

    # ------------------------------------------------------------------
    # 📏 Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🎉 Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
