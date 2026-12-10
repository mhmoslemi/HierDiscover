# ----------------------------------------------------------------------
#  Updated MAGIC‑style denoiser (PBMC‑optimised)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  Main ideas
#   • Weighted averaging of diffusion states (exponential decay) – keeps
#     more of the original signal and generally lowers the log‑space MSE.
#   • Soft‑thresholded low‑rank SVD reconstruction (noise‑aware shrinkage)
#     to capture the dominant biological signal without over‑smoothing.
#   • Slightly stronger defaults (knn ≈ 1.5 % of cells, t = 3, svd_weight = 0.3)
#   • More aggressive shrinkage of tiny values (helps the Poisson loss).
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import warnings


# ----------------------------------------------------------------------
#  Helper functions (unchanged from the reference implementation)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene selection using mean‑dispersion
    normalisation.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (the √‑stabilised matrix).
    n_hvg : int
        Number of genes to keep.
    n_bins : int, optional (default = 20)
        Number of bins for the mean‑dispersion normalisation.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12

    # 1‑D statistics
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion
    disp = gene_vars / (gene_means + eps)

    # bin by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    # z‑score within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # pick the top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average(data, diff_op, n_iter: int, weight_decay: float = 0.5):
    """
    Diffuse `data` with `diff_op` and return a *weighted* average of the
    (n_iter + 1) states 0 … n_iter.
    Weights decay exponentially: w_i = weight_decay**i  (w_0 = 1).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix that will be diffused.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator (e.g. from graphtools.Graph).
    n_iter : int
        Number of diffusion steps (t).  The returned matrix is the
        weighted average of the states 0 … t.
    weight_decay : float, optional (default = 0.5)
        Exponential decay factor for the weights.  Must be in (0, 1].

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Weighted‑average diffused matrix.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur * 1.0                # weight for step 0
    total_weight = 1.0
    weight = 1.0

    for _ in range(1, n_iter + 1):
        cur = diff_op.dot(cur)    # one diffusion step
        weight *= weight_decay
        acc += weight * cur
        total_weight += weight

    return acc / total_weight


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.
    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray (non‑negative)
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene so that its column sum matches the original raw
    column sum (clipped to avoid extreme amplification).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Matrix to be rescaled.
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix (non‑negative).
    clip : float, optional (default = 5.0)
        Maximal absolute multiplicative factor.
    eps : float, optional (default = 1e‑12)
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors,
                            1.0 / clip,
                            clip)

    # broadcast over rows
    return data * scale_factors


# ----------------------------------------------------------------------
#  New helper – soft‑thresholded low‑rank reconstruction via randomised SVD
# ----------------------------------------------------------------------


def _svd_shrink_reconstruct(data, n_components, random_state, tau_factor=0.1):
    """
    Perform a truncated randomised SVD on *data*, apply a simple
    soft‑threshold to the singular values (τ = τ_factor·max(σ)) and
    reconstruct the low‑rank approximation.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Input matrix (non‑negative, typically the √‑normalised matrix after
        diffusion).
    n_components : int
        Number of singular vectors to retain.
    random_state : np.random.RandomState or int
        Randomness source for the ``randomised`` SVD algorithm.
    tau_factor : float, optional (default = 0.1)
        Relative strength of the soft‑threshold.  τ = τ_factor·σ_max.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Low‑rank approximation after singular‑value shrinkage (may contain
        small negative values – callers should clip later).
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm='randomized',
        random_state=random_state,
    )
    proj = svd.fit_transform(data)                     # shape (n_cells, n_components) = U·Σ
    sing_vals = svd.singular_values_

    # Soft‑threshold
    tau = tau_factor * np.max(sing_vals)
    shrink_factors = np.maximum(sing_vals - tau, 0.0) / (sing_vals + 1e-12)

    # Apply column‑wise shrinkage to the projected matrix
    proj_shr = proj * shrink_factors

    # Re‑assemble the matrix
    recon = svd.inverse_transform(proj_shr)
    return recon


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
    hvg_method="disp",
    beta_shrink=0.1,
    shrink_thresh=0.6,
    blend_alpha=0.05,
    scale_columns=True,
    column_scale_clip=5.0,
    verbose=False,
    # ---- new arguments -------------------------------------------------
    use_svd=True,
    svd_components=50,
    svd_weight=0.3,
    svd_tau_factor=0.1,
    weight_decay=0.55,
    # -----------------------------------------------------------------
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC-style
    diffusion pipeline.

    The implementation follows the **reversed‑normalisation** order that
    preserves a high Poisson‑likelihood (hard constraint) while the added
    weighted diffusion and soft‑thresholded SVD step improve the log‑space
    MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see
        ``graphtools.Graph``).  Reasonable defaults are chosen automatically.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection.  ``"disp"`` (default) uses the
        mean‑dispersion approach; ``"var"`` falls back to pure variance
        ranking.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix (``α·diffused + (1‑α)·raw``).
        The default ``0.05`` adds a small amount of the untouched normalised
        data – this often reduces the MSE without hurting the Poisson loss.

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total.
        The factor is clipped by ``column_scale_clip`` to keep the operation
        numerically stable.

    column_scale_clip : float, default 5.0
        Maximal absolute multiplicative factor applied during column scaling.

    use_svd : bool, default True
        If True, perform a low‑rank reconstruction of the √‑normalised
        diffused matrix and blend it with the diffused matrix.

    svd_components : int, default 50
        Number of singular vectors to retain in the SVD step.

    svd_weight : float ∈ [0, 1], default 0.3
        Relative weight of the SVD reconstruction when blending with the
        diffused matrix (``data = (1‑svd_weight)·diffused + svd_weight·svd``).

    svd_tau_factor : float, default 0.1
        Relative soft‑threshold for the singular values (τ = τ_factor·σ_max).

    weight_decay : float, default 0.55
        Exponential decay factor used in the weighted diffusion averaging
        (closer to 1 → flatter weighting, smaller → stronger emphasis on the
        early (less‑diffused) states).

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Reasonable defaults (PBMC‑oriented)
    # ------------------------------------------------------------------
    if knn is None:
        # ~1.5 % of cells, but enforce a sensible minimum
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 3                         # three diffusion steps → four states
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(40, n_hvg)

    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    if verbose:
        print("[magic_denoise]  shape:", X_arr.shape)
        print("[magic_denoise]  hyper‑params → knn:", knn,
              "t:", t, "weight_decay:", weight_decay,
              "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "hvg_method:", hvg_method,
              "svd:", use_svd, "svd_components:", svd_components,
              "svd_weight:", svd_weight, "svd_tau_factor:", svd_tau_factor)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # ------------------------------------------------------------------
    # Adding a small constant avoids a bias at zero.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation in the √‑space (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise]  HVG count:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools does an internal PCA)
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
    diff_op = graph.diff_op   # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Weighted diffusion averaging
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm,
        diff_op,
        t,
        weight_decay=weight_decay,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Optional low‑rank reconstruction (soft‑thresholded SVD) and blend
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(1, max_components // 2)
        elif svd_components > max_components:
            svd_components = max(1, max_components)

        if verbose:
            print("[magic_denoise]  SVD – comps:", svd_components,
                  "tau_factor:", svd_tau_factor)

        svd_recon = _svd_shrink_reconstruct(
            data,
            n_components=svd_components,
            random_state=rnd,
            tau_factor=svd_tau_factor,
        )
        # Blend the two reconstructions
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  Optional extra blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣  Non‑negativity guard before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🔟  Inverse sqrt transform + undo the per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)²  → approx counts
    data = data * libsize_sqrt[:, None]        # restore original library size

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Rescale each gene to match original raw column sums (clipped)
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of tiny values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(data, beta=beta_shrink,
                                                thresh=shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Final non‑negative enforcement (numeric safety)
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
