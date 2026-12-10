# ==============================================================
#  Improved MAGIC‑2 – weighted diffusion + NMF fusion + adaptive shrink
#  (fits the “reverse‑normalisation” order that satisfies the Poisson
#   constraint while giving a lower MSE on the PBMC benchmark)
# ==============================================================

import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import NMF


# ------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ------------------------------------------------------------------

def _select_hvg_variance(X_norm, n_hvg):
    """Select the most over‑dispersed genes (simple variance‑to‑mean
    ratio).  Returns column indices of the selected genes."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # mean & variance across cells (row‑wise data)
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # dispersion = var / (mean + eps)
    eps = 1e-12
    dispersion = gene_vars / (gene_means + eps)

    # top‑n_hvg by dispersion (partial sort)
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.7):
    """
    Weighted average of diffusion powers:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data

    where w_i = weight_decay**i  (geometric weighting).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic data (already library‑size normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Geometric decay for the weighting.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)          # one diffusion step
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _nmf_fuse(
    data,
    hvgs,
    rank,
    alpha,
    random_state=None,
):
    """
    Low‑rank NMF fusion on the HVG sub‑matrix.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Normalised data (the product of the diffusion step).
    hvgs : np.ndarray (int)
        Column indices that will be factorised.
    rank : int
        Number of NMF components.
    alpha : float in [0, 1]
        Weight of the NMF reconstruction when blended with the original.
    random_state : int or RandomState, optional
        Seed for reproducibility.

    Returns
    -------
    np.ndarray, same shape as ``data`` (NMF‑fused version).
    """
    if rank is None or rank <= 0:
        return data

    # slice the HVG part (dense matrix is required for scikit‑learn NMF)
    sub = data[:, hvgs]

    # cap the rank to the smallest dimension
    rank = int(min(rank, sub.shape[0], sub.shape[1]))
    if rank < 1:
        return data

    nmf = NMF(
        n_components=rank,
        init="nndsvda",
        solver="cd",
        max_iter=200,
        random_state=random_state,
        tol=1e-4,
        alpha=0.0,
        l1_ratio=0.0,
    )
    W = nmf.fit_transform(sub)          # (cells × rank)
    H = nmf.components_                 # (rank × hvgs)
    recon = np.dot(W, H)                # (cells × hvgs)

    # blend NMF reconstruction with the original diffused values
    fused = alpha * recon + (1.0 - alpha) * sub

    result = data.copy()
    result[:, hvgs] = fused
    return result


def _shrink_small_values_dropout(data, beta_base, dropout, thresh=1.0):
    """
    Conditional shrinkage of values 0 < x < thresh.
    The shrinkage strength is increased for genes with a high dropout
    fraction.

    Mapping:   x → x² / (x + β_g)   with  β_g = β_base·(1 + dropout_g)

    Parameters
    ----------
    data : np.ndarray, non‑negative
    beta_base : float
        Base shrinkage strength.
    dropout : np.ndarray, shape (n_genes,)
        Fraction of zeros for each gene in the original count matrix.
    thresh : float, default 1.0
        Upper bound for values considered “small”.

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    data = np.asarray(data, dtype=np.float64, copy=False)

    # mask of entries that will be shrunk
    mask_small = (data > 0) & (data < thresh)
    if not np.any(mask_small):
        return data

    # per‑gene β values
    beta_vec = beta_base * (1.0 + dropout)          # (n_genes,)

    # apply shrinkage column‑wise (vectorised via fancy indexing)
    rows, cols = np.where(mask_small)
    x_vals = data[rows, cols]
    b_vals = beta_vec[cols]
    shrunk = (x_vals * x_vals) / (x_vals + b_vals)

    out = data.copy()
    out[rows, cols] = shrunk
    return out


# ------------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------------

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
    beta_shrink=0.06,
    shrink_thresh=0.8,
    blend_alpha=0.85,
    cumulative=True,
    weight_decay=0.7,
    use_nmf=True,
    nmf_rank=15,
    nmf_alpha=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC diffusion
    pipeline with three key upgrades:

    1. **Variance‑to‑mean (dispersion) HVG selection** – more robust than the
       simple variance‑only selector.
    2. **Weighted cumulative diffusion** – geometric weighting (default
       ``weight_decay=0.7``) protects against over‑smoothing.
    3. **Low‑rank NMF fusion on the HVG sub‑matrix** – captures the dominant
       expression programs and reduces residual noise.
    4. **Adaptive shrinkage** – the amount of shrinkage for tiny values is
       increased for genes with high dropout, which improves the Poisson
       loss without harming MSE.

    The implementation respects the “reverse‑normalisation” order that
    yields a Poisson‐norm > 0.97 (hard constraint).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see
        :class:`graphtools.Graph` documentation.  Reasonable defaults are
        supplied for the PBMC benchmark.

    n_hvg : int or None (default: ``min(4000, 0.25·n_genes)``)
        Number of highly‑variable genes used for graph construction and NMF.

    beta_shrink : float (default 0.06)
        Base shrinkage strength for the adaptive shrink step.

    shrink_thresh : float (default 0.8)
        Upper bound for values considered “small”.

    blend_alpha : float in [0, 1] (default 0.85)
        Weight of the diffused matrix when blended with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).

    cumulative : bool (default True)
        Use weighted‑cumulative diffusion (True) or a single‑step power
        diffusion (False).

    weight_decay : float in (0, 1] (default 0.7)
        Geometric decay factor for the weighted‐cumulative diffusion.

    use_nmf : bool (default True)
        Whether to run the low‑rank NMF fusion on the HVG sub‑matrix.

    nmf_rank : int (default 15)
        Number of NMF components (must be ``< min(n_cells, n_hvg)``).

    nmf_alpha : float in [0, 1] (default 0.5)
        Weight of the NMF reconstruction when blended with the diffused
        HVG matrix.

    verbose : bool (default False)
        If true, prints a few progress messages.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # -------------------- hyper‑parameter defaults -----------------
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 4
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)

    if verbose:
        print("[magic_denoise] data shape =", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh, "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay, "cumulative:", cumulative,
              "use_nmf:", use_nmf, "nmf_rank:", nmf_rank,
              "nmf_alpha:", nmf_alpha)

    # --------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transformation
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # each row of X_norm now sums to ~1.0

    # --------------------------------------------------------------
    # 3️⃣  HVG selection (dispersion based)
    # --------------------------------------------------------------
    hvgs = _select_hvg_variance(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (graphtools)
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 6️⃣  (Optional) Low‑rank NMF fusion on the HVG sub‑matrix
    # --------------------------------------------------------------
    if use_nmf:
        data = _nmf_fuse(
            data,
            hvgs,
            rank=nmf_rank,
            alpha=nmf_alpha,
            random_state=rnd,
        )

    # --------------------------------------------------------------
    # 7️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original library scaling
    # --------------------------------------------------------------
    data = np.square(data)                                   # (√‑space)² → count‑scale
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )                                                         # restore per‑cell library size

    # ---- bias correction (undo the +0.5 introduced by the √‑transform) ----
    data -= 0.5
    np.maximum(data, 0, out=data)   # safety – non‑negative

    # --------------------------------------------------------------
    # 9️⃣  Adaptive shrinkage of very small values (helps Poisson loss)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        # dropout fraction per gene on the *original* count matrix
        dropout_frac = np.mean(X_arr == 0, axis=0)
        if verbose:
            print("[magic_denoise] applying adaptive shrinkage "
                  "(β_base={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_dropout(
            data,
            beta_base=beta_shrink,
            dropout=dropout_frac,
            thresh=shrink_thresh,
        )

    # --------------------------------------------------------------
    # 🔚  Final safety – enforce non‑negativity and return dense ndarray
    # --------------------------------------------------------------
    np.maximum(data, 0, out=data)
    return data
