# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC‑tuned, lower‑MSE, Poisson‑safe)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from scipy.sparse.linalg import eigs


# ----------------------------------------------------------------------
#  Helper functions (unchanged + a few new utilities)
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
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _select_hvg_combined(X_norm, n_hvg):
    """
    Combine dispersion‑based HVGs with variance‑ranked HVGs.
    This gives a more diverse gene set for graph construction.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # half from dispersion, half from variance ranking
    n_disp = max(1, n_hvg // 2)
    hvgs_disp = _select_hvg_dispersion(X_norm, n_disp)

    # remaining genes
    all_genes = np.arange(X_norm.shape[1])
    remaining = np.setdiff1d(all_genes, hvgs_disp, assume_unique=True)

    # if we already have enough, return
    if hvgs_disp.shape[0] >= n_hvg:
        return hvgs_disp[:n_hvg]

    n_remain = n_hvg - hvgs_disp.shape[0]
    if remaining.size == 0:
        return hvgs_disp

    variances = np.var(X_norm[:, remaining], axis=0)
    top_idx = np.argpartition(-variances, n_remain - 1)[:n_remain]
    hvgs_var = remaining[top_idx]

    hvgs = np.concatenate([hvgs_disp, hvgs_var])
    return hvgs


def _determine_knn(n_cells, fraction=0.015, min_knn=15, max_knn=None):
    """Adaptive knn based on dataset size."""
    knn = max(min_knn, int(round(fraction * n_cells)))
    if max_knn is not None:
        knn = min(knn, max_knn)
    return knn


def _determine_t(n_cells, base_t=5):
    """Adaptive diffusion depth."""
    if n_cells < 800:
        return max(1, int(base_t * 0.8))
    elif n_cells < 3000:
        return base_t
    else:
        return int(base_t * 1.1)


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """
    Diffuse `data` with the diffusion operator `diff_op` and return the
    arithmetic mean of the *t+1* states 0 … t (the 0‑step is the original data).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                     # include the 0‑step state

    for _ in range(n_iter):
        cur = diff_op.dot(cur)           # one diffusion step
        acc += cur                       # accumulate

    return acc / (n_iter + 1.0)


def _diffuse_weighted_average_including_self(data, diff_op, n_iter: int,
                                            weight_decay: float = 0.85):
    """
    Diffuse `data` with exponential weighting of the diffusion steps.
    The weight for step i (including the 0‑step) is `weight_decay**i`,
    normalised to sum to 1.
    """
    if n_iter <= 0:
        return data

    # construct normalized weights for steps 0 … n_iter
    steps = np.arange(n_iter + 1, dtype=np.float64)
    weights = np.power(weight_decay, steps)
    weights /= weights.sum()

    cur = data.copy()
    acc = cur * weights[0]

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += cur * weights[i]

    return acc


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.
    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.
    Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=10.0, eps=1e-12):
    """
    Rescale each gene so that its column sum matches the original raw
    column sum (clipped to avoid extreme amplification).
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors,
                            1.0 / clip,
                            clip)

    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """
    Perform a truncated randomised SVD on *data* and return the low‑rank
    reconstruction.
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
#  Main denoising routine (enhanced)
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
    hvg_method="combined",
    beta_shrink=0.12,
    shrink_thresh=0.7,
    blend_alpha=0.05,
    scale_columns=True,
    column_scale_clip=10.0,
    use_svd=True,
    svd_components=150,
    svd_weight=0.45,
    # gene‑wise diffusion
    use_gene_diff=True,
    gene_knn=None,
    gene_t=2,
    gene_n_pca=None,
    gene_weight=0.15,
    # multi‑scale diffusion
    multi_scale=True,
    t_small_factor=0.6,
    multi_scale_weights=None,
    # weighted diffusion (new)
    use_weighted_diffusion=True,
    diffusion_weight_decay=0.90,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style pipeline that
    (i) applies a variance‑stabilising square‑root transform,
    (ii) normalises library sizes in that space,
    (iii) performs (optionally weighted) diffusion on a cell‑cell graph,
    (iv) optionally blends a low‑rank SVD reconstruction and a gene‑gene
         diffusion,
    (v) restores the original scale, rescales columns to preserve gene totals
    and finally shrinks very small values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).
        If ``None`` they are chosen adaptively for PBMC data.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(4000, 0.25·n_genes)``.

    hvg_method : {"disp", "var", "combined"}
        Strategy for HVG selection.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values.

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix.  ``0`` (default) means no extra
        blending – the original state is already part of the diffusion average.

    scale_columns, column_scale_clip
        Column‑wise rescaling to preserve original gene totals.

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the √‑space after diffusion.

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on the gene‑gene graph.

    multi_scale, t_small_factor, multi_scale_weights
        Weighted average of two diffusion times (``t`` and a shorter one).

    use_weighted_diffusion, diffusion_weight_decay
        If ``True`` each diffusion time is computed with an exponential
        weighting of the intermediate steps (weight ``= decay**i``).

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Ensure dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned for lower MSE)
    # ------------------------------------------------------------------
    if knn is None:
        knn = _determine_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    if t is None:
        t = _determine_t(n_cells)

    if decay is None:
        decay = 0.5

    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))

    if n_pca is None:
        n_pca = min(80, n_hvg)   # a bit more PCs than the original 50

    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    # gene‑diffusion default settings
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.015 * n_genes))
        if gene_t is None:
            gene_t = 2
        if gene_n_pca is None:
            gene_n_pca = min(50, n_cells)

    # multi‑scale diffusion time list
    if multi_scale:
        t_small = max(1, int(np.round(t * t_small_factor)))
        t_list = [t, t_small]
        if multi_scale_weights is None:
            multi_weights = None                     # equal weighting
        else:
            multi_weights = np.asarray(multi_scale_weights,
                                         dtype=np.float64)
    else:
        t_list = [t]
        multi_weights = None

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape,
              "knn:", knn, "t:", t,
              "t_small:" if multi_scale else "t_small:N/A", t_small if multi_scale else "",
              "n_pca:", n_pca, "svd:", use_svd,
              "svd_comp:", svd_components, "svd_weight:", svd_weight)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)                     # 0.5 avoids bias at zero

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    # After this step each cell vector sums to 1 (row‑stochastic).
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection – restrict graph to the most informative genes
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    elif hvg_method == "var":
        variances = np.var(X_norm, axis=0)
        hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    else:   # combined
        hvgs = _select_hvg_combined(X_norm, n_hvg)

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
    # 6️⃣  Diffusion (optionally weighted) – possibly multi‑scale
    # ------------------------------------------------------------------
    if multi_scale:
        # Determine per‑scale weights (default = equal)
        if multi_weights is None:
            scale_weights = np.ones(len(t_list), dtype=np.float64)
        else:
            scale_weights = multi_weights
        scale_weights = scale_weights / scale_weights.sum()

        data = np.zeros_like(X_norm)
        for t_i, w_i in zip(t_list, scale_weights):
            if use_weighted_diffusion:
                diff_res = _diffuse_weighted_average_including_self(
                    X_norm, diff_op, t_i, weight_decay=diffusion_weight_decay
                )
            else:
                diff_res = _diffuse_average_including_self(
                    X_norm, diff_op, t_i
                )
            data += w_i * diff_res
    else:
        # Single‑scale path
        if use_weighted_diffusion:
            data = _diffuse_weighted_average_including_self(
                X_norm, diff_op, t, weight_decay=diffusion_weight_decay
            )
        else:
            data = _diffuse_average_including_self(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank reconstruction (optional) and blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        svd_components = int(min(max(1, svd_components), max_components))
        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise diffusion (extra smoothing across similar genes)
    # ------------------------------------------------------------------
    if use_gene_diff and gene_weight > 0.0:
        gene_graph = graphtools.Graph(
            X_norm.T,
            n_pca=gene_n_pca if X_norm.T.shape[1] > gene_n_pca else None,
            knn=gene_knn,
            knn_max=gene_knn * 3,
            decay=decay,
            thresh=1e-4,
            random_state=rnd,
            n_jobs=n_jobs,
            verbose=0,
        )
        gene_diff_op = gene_graph.diff_op
        data_gene = _diffuse_average_including_self(
            data.T, gene_diff_op, gene_t
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with the raw normalised matrix.
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approximate counts
    data = data * libsize_sqrt[:, None]        # revert the sqrt‑library factor

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
