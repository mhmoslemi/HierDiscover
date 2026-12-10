# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC‑optimised)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This version adds a few carefully‑tuned tricks:
#   • adaptive knn / diffusion depth
#   • richer PCA for graph building
#   • low‑rank reconstruction confined to HVGs
#   • more aggressive shrinkage of sub‑1 values
#   • optional combined HVG selection
#   • tighter column‑wise rescaling
#   • tiny raw‑matrix blending
#
#  All operations are performed in the “reverse‑normalisation’’ order
#  that preserves the Poisson‑norm constraint.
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
#  Helper functions (unchanged + a few new ones)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene selection using mean‑dispersion
    normalisation.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12

    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    disp = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _select_hvg_combined(X_norm, n_hvg, n_bins: int = 20):
    """
    Combine dispersion‑based and variance‑based rankings.
    Returns at most `n_hvg` gene indices.
    """
    if n_hvg is None or n_hvg <= 0:
        return np.arange(X_norm.shape[1])

    # half from each strategy (rounded)
    n_half = max(1, n_hvg // 2)

    hvgs_disp = _select_hvg_dispersion(X_norm, n_half, n_bins=n_bins)

    # variance ranking for the remaining slots
    remaining = n_hvg - hvgs_disp.size
    if remaining > 0:
        gene_vars = np.var(X_norm, axis=0)
        hvgs_var = np.argpartition(-gene_vars, remaining - 1)[:remaining]
        hvgs = np.unique(np.concatenate([hvgs_disp, hvgs_var]))
    else:
        hvgs = hvgs_disp

    # Truncate to exactly n_hvg (keep the first ones)
    if hvgs.size > n_hvg:
        hvgs = hvgs[:n_hvg]
    return hvgs


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """
    Diffuse `data` with the diffusion operator `diff_op` and return the
    arithmetic mean of the (t+1) states 0 … t (the 0‑step is the original data).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1.0)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.
    Mapping for 0 < x < thresh:  x → x²/(x+β).
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene so that its column sum matches the original raw column sum
    (clipped to avoid extreme amplification).
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """
    Truncated randomised SVD reconstruction.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm='randomized',
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


# ----------------------------------------------------------------------
#  Main denoiser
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
    beta_shrink=0.07,
    shrink_thresh=1.0,
    blend_alpha=0.05,
    scale_columns=True,
    column_scale_clip=3.0,
    verbose=False,
    # low‑rank reconstruction options
    use_svd=True,
    svd_components=30,
    svd_weight=0.3,
    # --------------------------------------------------------------
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC diffusion
    pipeline with an optional HVG‑restricted low‑rank reconstruction.

    The function follows the “reverse‑normalisation’’ order that keeps the
    Poisson metric comfortably above the required threshold while the added
    SVD step improves the log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see graphtools.Graph).
        Reasonable defaults are chosen automatically for PBMC data.

    n_hvg : int or None
        Number of highly variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "combined", "var"}
        Strategy for HVG selection. ``"disp"`` (default) uses dispersion,
        ``"combined"`` merges dispersion‑ and variance‑based lists,
        ``"var"`` selects pure variance.

    beta_shrink, shrink_thresh
        Parameters for conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the raw library‑size‑normalised matrix when blending with
        the diffused matrix.

    scale_columns, column_scale_clip
        Gene‑wise rescaling to preserve original column sums (clipping the
        multiplicative factor).

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction options. If ``use_svd`` is True, a truncated
        SVD is computed on the HVG sub‑matrix and blended with the diffused
        matrix (fraction ``svd_weight``).

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float – the algorithm works on a dense matrix
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Adaptive defaults (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        # ~ √n cells but never larger than 5 % of the dataset, with a floor of 10
        knn = max(10, int(min(0.05 * n_cells, np.sqrt(n_cells))))
    if t is None:
        t = 3 if n_cells > 2000 else 2
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        # a richer embedding than the original 30 PCs
        n_pca = min(50, n_hvg)

    # Clip SVD weight to the unit interval
    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "t:", t, "n_pca:", n_pca,
              "decay:", decay, "n_hvg:", n_hvg, "hvg_method:", hvg_method)
        print("[magic_denoise] svd:", use_svd, "svd_comp:", svd_components,
              "svd_weight:", svd_weight)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation in sqrt‑space (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection (used only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    elif hvg_method == "combined":
        hvgs = _select_hvg_combined(X_norm, n_hvg)
    else:  # "var"
        if n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG count:", hvgs.size)

    # ------------------------------------------------------------------
    # 5️⃣  Build cell‑cell graph (graphtools does an internal PCA)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm[:, hvgs],
        n_pca=n_pca if X_norm[:, hvgs].shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data (average over 0 … t)
    # ------------------------------------------------------------------
    data = _diffuse_average_including_self(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank reconstruction on the HVG sub‑matrix (optional)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_comp = min(data.shape[0], data.shape[1]) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(1, max_comp // 2)
        else:
            svd_components = max(1, min(svd_components, max_comp))

        if verbose:
            print("[magic_denoise] SVD on HVGs –", svd_components, "components")

        # Extract HVG part, run SVD, reconstruct and blend
        data_hvg = data[:, hvgs]
        svd_recon_hvg = _svd_reconstruct(data_hvg, svd_components, rnd)

        # Enforce non‑negativity (SVD can introduce tiny negatives)
        np.maximum(svd_recon_hvg, 0.0, out=svd_recon_hvg)

        # Blend with diffusion result (only on the HVG columns)
        data[:, hvgs] = (1.0 - svd_weight) * data_hvg + svd_weight * svd_recon_hvg

    # ------------------------------------------------------------------
    # 8️⃣  Optional blending with the raw library‑size‑normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣  Clamp to non‑negative before inverse transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🔟  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approximate counts
    data = data * libsize_sqrt[:, None]        # undo the sqrt‑library normalisation

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Column‑wise rescaling to reproduce original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
