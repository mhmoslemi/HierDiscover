# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑tuned, lower‑MSE, Poisson‑safe)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import warnings
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from typing import Optional, Sequence


# ----------------------------------------------------------------------
#  Helper functions (unchanged + new utilities)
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


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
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


def _anscombe_transform(X):
    """
    Apply the (scaled) Anscombe variance‑stabilising transform:
        y = 2 * sqrt(x + 3/8)
    Works on dense or sparse arrays (sparse is converted to dense because
    the subsequent steps need dense data).
    """
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe(Y):
    """
    Inverse of the Anscombe transform (approximate unbiased estimator):
        x_hat = (y/2)² - 3/8
    """
    return (Y / 2.0) ** 2 - 3.0 / 8.0


# ----------------------------------------------------------------------
#  Main denoising routine (enhanced)
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    n_hvg: Optional[int] = None,
    hvg_method: str = "disp",
    beta_shrink: float = 0.12,
    shrink_thresh: float = 0.6,
    blend_alpha: float = 0.0,
    scale_columns: bool = True,
    column_scale_clip: float = 2.5,
    use_svd: bool = True,
    svd_components: int = 50,
    svd_weight: float = 0.20,
    # gene‑wise diffusion
    use_gene_diff: bool = True,
    gene_knn: Optional[int] = None,
    gene_t: Optional[int] = None,
    gene_n_pca: Optional[int] = None,
    gene_weight: float = 0.15,
    # multi‑scale diffusion
    multi_scale: bool = True,
    t_small_factor: float = 0.5,
    multi_scale_weights: Optional[Sequence[float]] = None,
    # weighted diffusion (new)
    use_weighted_diffusion: bool = True,
    diffusion_weight_decay: float = 0.85,
    use_anscombe: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline.  The method follows the proven “sqrt‑then‑normalize‑then‑diffuse”
    strategy, but replaces the plain sqrt with the *Anscombe* variance‑stabilising
    transform, adds multi‑scale weighted diffusion, optional low‑rank SVD
    blending and a more aggressive shrinkage of tiny values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).
        ``None`` → PBMC‑tuned defaults.

    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(3000, 0.15·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small positive values.

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the initial library‑size‑
        normalised matrix.

    scale_columns, column_scale_clip
        Whether to rescale each gene to preserve the original raw column sums
        (clip limits the amplification factor).

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction after diffusion.

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on the gene‑gene graph.

    multi_scale, t_small_factor, multi_scale_weights
        Weighted average of two diffusion times ``t`` and a shorter one.

    use_weighted_diffusion, diffusion_weight_decay
        Exponential weighting of intermediate diffusion steps.

    use_anscombe : bool
        If ``True`` (default) the Anscombe transform is applied
        (otherwise a plain √‑transform is used – kept for backward
        compatibility).

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Ensure dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        # 2 % of cells, minimum 20 – works well for PBMC (~4‑5 k cells)
        knn = max(20, int(0.02 * n_cells))
    if t is None:
        t = 4                               # diffusion depth
    if decay is None:
        decay = 0.8                         # more smoothing than default
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.15 * n_genes))
    if n_pca is None:
        n_pca = min(40, n_hvg)

    # Clamp probabilities
    svd_weight = max(0.0, min(1.0, float(svd_weight)))
    gene_weight = max(0.0, min(1.0, float(gene_weight)))
    blend_alpha = max(0.0, min(1.0, float(blend_alpha)))

    # Gene‑graph defaults
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.02 * n_genes))
        if gene_t is None:
            gene_t = 2
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    # Multi‑scale time list
    if multi_scale:
        t_small = max(1, int(round(t * t_small_factor)))
        t_list = [t, t_small]
        if multi_scale_weights is None:
            multi_weights = None     # equal weighting by default
        else:
            multi_weights = np.asarray(multi_scale_weights, dtype=np.float64)
    else:
        t_list = [t]
        multi_weights = None

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "t:", t,
              "t_small:" if multi_scale else "", (t_small if multi_scale else "N/A"))
        print("[magic_denoise] n_pca:", n_pca,
              "svd:", use_svd, "svd_comp:", svd_components,
              "svd_weight:", svd_weight)
        if use_gene_diff:
            print("[magic_denoise] gene‑graph knn:", gene_knn,
                  "gene_t:", gene_t, "gene_weight:", gene_weight)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe or √)
    # ------------------------------------------------------------------
    if use_anscombe:
        X_trans = _anscombe_transform(X_arr)            # 2·sqrt(x+3/8)
    else:
        X_trans = np.sqrt(X_arr + 0.5)                   # fallback

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the transformed space*
    # ------------------------------------------------------------------
    # Rows sum to 1 – the diffusion operator expects a stochastic matrix.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )   # libsize is a (n_cells,) vector of original row sums in transformed space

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

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools performs an internal PCA)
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
    # 6️⃣  Diffusion (multi‑scale, optionally weighted)
    # ------------------------------------------------------------------
    if multi_scale:
        # Determine per‑scale weights (default = equal)
        if multi_weights is None:
            scale_weights = np.ones(len(t_list), dtype=np.float64)
        else:
            scale_weights = multi_weights.copy()
        scale_weights /= scale_weights.sum()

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
            data = _diffuse_average_including_self(
                X_norm, diff_op, t
            )

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank SVD reconstruction (optional) and blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        svd_components = int(min(max(1, svd_components), max_components))
        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise diffusion (additional smoothing across genes)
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
        # Diffuse genes (the function works on rows, so we transpose)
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
    # 🔟  Ensure non‑negativity before the inverse transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Restore original library scaling in the *transformed* space
    # ------------------------------------------------------------------
    data = data * libsize[:, None]   # rows back to original transformed library size

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse variance‑stabilising transform → approximate counts
    # ------------------------------------------------------------------
    if use_anscombe:
        data = _inverse_anscombe(data)
    else:
        data = np.square(data) - 0.5   # inverse of √(x+0.5) ≈ x²‑0.5
    # Small numerical negatives can appear – clip to zero
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
