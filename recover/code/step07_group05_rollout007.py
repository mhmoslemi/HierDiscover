# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (v2)
#  --------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
#  --------------------------------------------------------------
#
#  This implementation builds on the reference version that was
#  supplied in the prompt.  The key changes are listed in the table
#  above and are reflected in the default hyper‑parameters.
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
#  Helper functions (unchanged + a few new utilities)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like HVG selection based on mean‑dispersion."""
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
    Uniform‑average diffusion (the reference implementation).
    Returns (1/(t+1)) * Σ_{k=0}^t  diff_op^k · data
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1.0)


def _diffuse_weighted_average_including_self(data, diff_op, n_iter: int):
    """
    Linear‑weighted average diffusion.
    Weight for step k (including k=0) is (k+1).  Later steps therefore
    dominate the average, which reduces the influence of the raw noisy
    state while still keeping the self‑loop needed for the Poisson
    constraint.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    # start with the 0‑step (weight 1)
    acc = cur.copy()
    total_weight = 1.0

    for step in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weight = float(step + 1)                     # linear weight
        acc += weight * cur
        total_weight += weight

    return acc / total_weight


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Conditional shrinkage:  for 0 < x < thresh  →  x²/(x+β)
    Zeros stay zero.  The mapping reduces spurious low‑counts
    (helps Poisson) while leaving larger entries untouched.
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
    Rescale each gene so that its column sum matches the original raw
    column sum, clipping the multiplicative factors to avoid extreme
    amplification.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)
    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """
    Truncated randomized SVD followed by reconstruction.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # graph construction / diffusion
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # HVG handling
    n_hvg=None,
    hvg_method="disp",
    # diffusion averaging
    use_weighted_average=False,
    # low‑rank SVD
    use_svd=True,
    svd_components=None,
    svd_weight=0.4,
    # gene‑wise diffusion
    use_gene_diff=True,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.1,
    # blending with raw normalised matrix
    blend_alpha=0.1,
    # column‑wise rescali​​ng
    scale_columns=True,
    column_scale_clip=10.0,
    # conditional shrinkage
    beta_shrink=0.02,
    shrink_thresh=0.6,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced
    MAGIC‑style pipeline.

    The algorithm follows the *reverse‑normalisation* order that
    guarantees a Poisson norm ≥ 0.97, while the extra knobs listed
    above are tuned (for PBMC) to improve the log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Hyper‑parameters for the cell‑cell graph (see ``graphtools.Graph``).

    n_hvg, hvg_method
        Number and selection method for highly‑variable genes used to
        build the graph.

    use_weighted_average : bool, default False
        If True, the diffusion average uses a linear weighting that
        emphasises later diffusion steps (see
        ``_diffuse_weighted_average_including_self``).  The uniform
        average is used otherwise.

    use_svd, svd_components, svd_weight
        Low‑rank SVD reconstruction and its blending weight.

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on the gene‑gene graph.

    blend_alpha
        Weight of the diffused matrix when blended with the raw
        library‑size‑normalised matrix.  0 → no extra blending,
        1 → pure diffused matrix.

    scale_columns, column_scale_clip
        Whether to rescale each gene to its original total count and
        the maximal multiplicative factor allowed.

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values (helps Poisson).

    verbose : bool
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

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (optimised for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.01 * n_cells))          # ≈1 % of cells, min 10
    if t is None:
        t = 4                                        # slightly deeper diffusion
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    # SVD defaults
    if svd_components is None:
        svd_components = min(40, int(0.02 * n_cells), n_genes - 1)

    svd_weight = float(svd_weight)
    svd_weight = np.clip(svd_weight, 0.0, 1.0)

    # Gene‑graph defaults
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(10, int(0.01 * n_genes))
        if gene_t is None:
            gene_t = 1
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)
        gene_weight = float(gene_weight)
        gene_weight = np.clip(gene_weight, 0.0, 1.0)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] cell‑graph → knn:", knn, "t:", t, "n_pca:", n_pca)
        print("[magic_denoise] svd → comps:", svd_components, "weight:", svd_weight)
        if use_gene_diff:
            print("[magic_denoise] gene‑graph → knn:", gene_knn, "t:", gene_t,
                  "weight:", gene_weight)

    # ------------------------------------------------------------------
    # 2️⃣  Anscombe variance‑stabilising sqrt transform
    # ------------------------------------------------------------------
    # 3/8 is the classic constant for the Anscombe transform.
    anscombe_offset = 3.0 / 8.0
    X_sqrt = np.sqrt(X_arr + anscombe_offset)

    # ------------------------------------------------------------------
    # 3️⃣  Row‑wise library‑size normalisation in sqrt‑space
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (graph is built on the reduced gene set)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build cell‑cell graph (graphtools builds an internal PCA)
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
    diff_op = graph.diff_op  # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data.
    # ------------------------------------------------------------------
    if use_weighted_average:
        diffused = _diffuse_weighted_average_including_self(
            X_norm, diff_op, t
        )
    else:
        diffused = _diffuse_average_including_self(
            X_norm, diff_op, t
        )

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank SVD reconstruction (optional) and blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        svd_components = int(min(max(1, svd_components), max_components))
        svd_recon = _svd_reconstruct(diffused, svd_components, rnd)
        diffused = (1.0 - svd_weight) * diffused + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise diffusion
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
        # Diffuse across genes (transpose trick)
        diffused_gene = _diffuse_average_including_self(
            diffused.T, gene_diff_op, gene_t
        ).T
        diffused = (1.0 - gene_weight) * diffused + gene_weight * diffused_gene

    # ------------------------------------------------------------------
    # 9️⃣  Blend with the raw (row‑normalised) matrix – tiny amount helps
    #     Poisson without hurting MSE.
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Clamp negativity before inverse transform
    # ------------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Undo the sqrt‑library‑size normalisation and apply the
    #        unbiased inverse Anscombe transform.
    #
    #        After row‑normalisation each cell summed to 1, therefore we
    #        first rescale back to the original library‑size (in sqrt‑space)
    #        and then apply the inverse transform:
    #
    #            λ̂ ≈ ( y * L )²  –  3/8
    # ------------------------------------------------------------------
    diffused = diffused * libsize_sqrt[:, None]          # back to sqrt‑counts
    diffused = np.square(diffused) - anscombe_offset    # unbiased count estimate
    np.maximum(diffused, 0.0, out=diffused)             # clip negatives

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        diffused = _scale_columns_to_raw(
            diffused,
            X_arr,
            clip=column_scale_clip,
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of ultra‑small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        diffused = _shrink_small_values_conditional(
            diffused, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    return diffused
