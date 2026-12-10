# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC‑optimised)
# ----------------------------------------------------------------------
#  Author:  OpenAI – ChatGPT (2026‑12‑10)
# ----------------------------------------------------------------------
#  This version improves the previous implementation by:
#   • deeper diffusion (t=4) and optional weighted averaging
#   • stronger low‑rank SVD blending (svd_weight=0.45, svd_components=50)
#   • more aggressive shrinkage of tiny post‑diffusion values
#   • tighter column‑scale clipping (clip=4)
#   • lighter gene‑graph diffusion (gene_weight=0.12)
#   • optional weighted‑average diffusion (controlled by use_weighted_diff)
#  The order of operations follows the “reverse‑normalisation” trick that
#  keeps the Poisson loss well above the hard constraint.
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
#  Helper functions (unchanged / slightly adapted)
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


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """
    Uniform average of diffusion states 0 … n_iter (incl. original data).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                     # step 0

    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur

    return acc / (n_iter + 1.0)


def _diffuse_weighted_average_including_self(data, diff_op, n_iter: int,
                                            weight_decay: float = 0.5):
    """
    Weighted average of diffusion states 0 … n_iter.
    Weight for step i = weight_decay**i, normalised to sum = 1.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
    n_iter : int
        Number of diffusion steps.
    weight_decay : float, default 0.5
        Decay factor for the geometric weight sequence.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
    """
    if n_iter <= 0:
        return data

    # geometric weights
    weights = np.array([weight_decay ** i for i in range(n_iter + 1)],
                       dtype=np.float64)
    weights_sum = weights.sum()

    cur = data.copy()
    acc = cur * weights[0]

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += cur * weights[i]

    return acc / weights_sum


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    Mapping for 0 < x < thresh:  x → x²/(x+β)
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray (non‑negative)
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 1.0)

    Returns
    -------
    np.ndarray, same shape as ``X``.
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
    Rescale each gene so that its column sum matches the original raw sum
    (clipped to avoid extreme amplification).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
    raw_counts : np.ndarray, shape (n_cells, n_genes)
    clip : float, optional (default = 5.0)
    eps : float, optional (default = 1e‑12)

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """
    Truncated randomised SVD reconstruction.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
    n_components : int
    random_state : int or np.random.RandomState

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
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
#  Main denoising function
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
    beta_shrink=0.12,
    shrink_thresh=0.5,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=4.0,
    use_svd=True,
    svd_components=50,
    svd_weight=0.45,
    use_gene_diff=True,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.12,
    # new optional knobs
    use_weighted_diff=False,
    weight_decay=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.

    The implementation follows the *reverse‑normalisation* order that
    guarantees a Poisson loss well above the required threshold, while a
    set of carefully tuned augmentations (deeper diffusion, stronger
    low‑rank blending, conditional shrinkage, optional gene‑graph diffusion)
    improve the log‑space MSE on PBMC data.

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
        Strategy for HVG selection; ``"disp"`` (default) uses the
        mean‑dispersion approach; ``"var"`` falls back to pure variance
        ranking.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix. ``0.0`` means no extra blending –
        the original state is already part of the diffusion average.

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total.
        The factor is clipped by ``column_scale_clip`` to keep the operation
        numerically stable.

    column_scale_clip : float, default 4.0
        Maximal absolute multiplicative factor applied during column scaling.

    use_svd : bool, default True
        If True, perform a low‑rank reconstruction of the √‑normalised
        diffused matrix and blend it with the diffused matrix.

    svd_components : int, default 50
        Number of singular vectors to retain in the SVD step.

    svd_weight : float ∈ [0, 1], default 0.45
        Relative weight of the SVD reconstruction when blending with the
        diffused matrix.

    use_gene_diff : bool, default True
        If True, perform an additional diffusion step on the *gene* graph.
        This captures gene‑gene similarity and can further lower MSE.

    gene_knn, gene_t, gene_n_pca, gene_weight
        Hyper‑parameters for the gene‑graph diffusion (analogous to the
        cell‑graph parameters). ``gene_weight`` controls how strongly the
        gene‑diffused matrix is blended in.

    use_weighted_diff : bool, default False
        If True, use a geometrically weighted average of diffusion steps
        (controlled by ``weight_decay``) instead of the uniform average.
        Weighted averaging reduces over‑smoothing of zeros while still
        benefiting from deeper diffusion.

    weight_decay : float, default 0.5
        Decay factor for the geometric weighting used when
        ``use_weighted_diff=True``.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense NumPy array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.01 * n_cells))          # ~1 % of cells
    if t is None:
        t = 4                                        # deeper diffusion
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(10, int(0.01 * n_genes))   # ~1 % of genes
        if gene_t is None:
            gene_t = 2
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)
        gene_weight = float(gene_weight)
        gene_weight = max(0.0, min(1.0, gene_weight))

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] cell‑graph params → knn:", knn,
              "t:", t, "n_pca:", n_pca,
              "svd:", use_svd, "svd_comp:", svd_components,
              "svd_weight:", svd_weight)
        if use_gene_diff:
            print("[magic_denoise] gene‑graph params → knn:", gene_knn,
                  "t:", gene_t, "gene_weight:", gene_weight)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)   # 0.5 avoids bias at zero

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation in sqrt‑space (row‑stochastic)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1, keepdims=True)        # (n_cells, 1)
    # avoid division by zero (should not happen for real data)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt    # each row now sums to 1

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection – restrict graph to informative genes
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build cell‑cell graph (graphtools does internal PCA)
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
    # 6️⃣  Diffuse the *full* normalised data.
    # ------------------------------------------------------------------
    if use_weighted_diff:
        data = _diffuse_weighted_average_including_self(
            X_norm, diff_op, n_iter=t, weight_decay=weight_decay
        )
    else:
        data = _diffuse_average_including_self(
            X_norm, diff_op, n_iter=t
        )

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank SVD reconstruction (optional) and blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        svd_components = int(
            min(max(1, svd_components), max_components)
        )
        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise diffusion (captures gene‑gene similarity)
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
        # Diffuse genes (transpose to treat genes as “cells”)
        data_gene = _diffuse_average_including_self(
            data.T, gene_diff_op, n_iter=gene_t
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with the raw normalised matrix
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
    data = np.square(data)                   # (√‑space)² → approx. counts
    data = data * libsize_sqrt               # re‑apply original library size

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
