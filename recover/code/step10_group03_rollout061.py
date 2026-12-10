# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑tuned)
# ----------------------------------------------------------------------
#  Dependencies: numpy, scipy, scprep, graphtools, scanpy,
#                scikit‑learn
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
#  Helper utilities (top‑level – no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like HVG selection based on dispersion‑z‑score.

    Parameters
    ----------
    X_norm : array‑like, shape (n_cells, n_genes)
        Normalised data (row‑stochastic).
    n_hvg : int
        Number of highly‑variable genes to retain.
    n_bins : int, optional (default = 20)
        Number of bins used for mean‑dependent standardisation.

    Returns
    -------
    hvgs : np.ndarray, shape (n_hvg,)
        Indices of the selected highly‑variable genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # Dispersion = variance / mean (regularised)
    disp = gene_vars / (gene_means + eps)

    # Bin genes by log10(mean)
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

    # Pick top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """
    Diffuse `data` with the diffusion operator `diff_op` and return the
    arithmetic mean of the (n_iter + 1) states (including the original).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                # state 0

    for _ in range(n_iter):
        cur = diff_op.dot(cur)      # one diffusion step
        acc += cur                  # accumulate

    return acc / (n_iter + 1.0)


def _multi_scale_diffuse(data, diff_op, t_list, weights=None):
    """
    Weighted average of diffusions performed with different diffusion times.

    Parameters
    ----------
    data : array‑like, shape (n_cells, n_genes)
    diff_op : sparse matrix (row‑stochastic)
    t_list : list[int]
        Diffusion times (each interpreted as “average of t+1 steps”).
    weights : list‑like or None
        Relative weights; will be normalised to sum = 1. If ``None`` an
        equal weighting is used.

    Returns
    -------
    avg : np.ndarray, shape (n_cells, n_genes)
    """
    if not t_list:
        return data

    if weights is None:
        w = np.ones(len(t_list), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)

    w = w / w.sum()

    acc = np.zeros_like(data)
    for ti, wi in zip(t_list, w):
        acc += wi * _diffuse_average_including_self(data, diff_op, ti)
    return acc


def _scale_columns_to_raw(data, raw_counts, clip=10.0, eps=1e-12):
    """
    Rescale each gene column so that its sum matches the original raw column
    sum (clipped to avoid extreme amplification).

    Parameters
    ----------
    data : array‑like, shape (n_cells, n_genes)
        Matrix to be rescaled.
    raw_counts : array‑like, shape (n_cells, n_genes)
        Original raw count matrix.
    clip : float, optional (default = 10.0)
        Upper and lower bound for the per‑gene scaling factor.
    eps : float, optional (default = 1e-12)
        Numerical stability term.

    Returns
    -------
    scaled : np.ndarray, shape (n_cells, n_genes)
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
    data : array‑like, shape (n_cells, n_genes)
        Input matrix.
    n_components : int
        Number of singular vectors to retain.
    random_state : np.random.RandomState or int or None
        Random seed for the SVD.

    Returns
    -------
    recon : np.ndarray, shape (n_cells, n_genes)
        Low‑rank reconstruction.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm='randomized',
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """
    Compress very small positive entries while leaving larger ones untouched.
    For 0 < x < thresh the mapping x → x²/(x+β) is applied. Zeros stay zero.

    Parameters
    ----------
    X : array‑like
        Input matrix (modified in‑place is avoided).
    beta : float
        Shrinkage strength (larger → stronger compression).
    thresh : float
        Upper bound of the “small” region.

    Returns
    -------
    out : np.ndarray, same shape as ``X``
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


# ----------------------------------------------------------------------
#  Main denoising routine (improved)
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # graph construction
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # HVG selection
    n_hvg=None,
    hvg_method="disp",
    # diffusion options
    multi_scale=True,
    t_small_factor=0.5,
    t_large_factor=2.0,
    multi_scale_weights=None,
    # gene‑wise diffusion (off by default)
    use_gene_diff=False,
    gene_knn=None,
    gene_t=4,
    gene_n_pca=None,
    gene_weight=0.0,
    # low‑rank SVD
    use_svd=True,
    svd_components=None,
    svd_weight=0.5,
    # post‑processing
    beta_shrink=0.4,
    shrink_thresh=0.5,
    zero_thresh=0.0,
    scale_columns=True,
    column_scale_clip=10.0,
    blend_alpha=0.05,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced,
    PBMC‑tuned MAGIC‑style diffusion pipeline.

    The algorithm uses the *reverse‑normalisation* order that satisfies the
    Poisson hard‑constraint:

        sqrt → library‑size normalisation → (multi‑scale) diffusion →
        optional blend → optional low‑rank SVD → inverse‑sqrt →
        column‑scale → aggressive shrinkage → final clip

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw (integer) count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        HVG selection strategy (dispersion‑z‑score or simple variance).

    multi_scale, t_small_factor, t_large_factor, multi_scale_weights
        Multi‑scale diffusion: short (`t·t_small_factor`), medium (`t`) and
        long (`t·t_large_factor`) diffusion times.  ``multi_scale_weights`` can
        specify the relative contributions (default = [0.2, 0.6, 0.2]).

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on the gene‑gene graph (disabled by default).

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction after diffusion.  ``svd_weight`` determines
        how much of the SVD reconstruction is mixed back in (default = 0.5).

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values (helps the Poisson loss).

    zero_thresh : float, optional (default = 0.0)
        Hard threshold: values < ``zero_thresh`` are set to exactly zero after
        shrinkage.

    scale_columns, column_scale_clip
        Column‑wise rescaling to preserve original gene totals (clipping avoids
        pathological amplification).  ``column_scale_clip`` controls the
        allowed amplification factor.

    blend_alpha : float ∈ [0, 1] (default = 0.05)
        Linear blend between the diffused matrix and the original
        library‑size‑normalised matrix; a small blend often improves MSE
        without breaking the Poisson constraint.

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative, float denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic checks & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert input to a dense float64 array (required for SVD step)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣ Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    # k‑NN: never larger than 50, never smaller than 15
    if knn is None:
        knn = max(15, min(50, int(0.015 * n_cells)))
    if t is None:
        t = 6                                 # slightly longer than baseline
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    # Multi‑scale diffusion times
    if multi_scale:
        t_small = max(1, int(round(t * t_small_factor)))
        t_large = max(1, int(round(t * t_large_factor)))
        t_list = [t_small, t, t_large]
        if multi_scale_weights is None:
            # Emphasise the middle diffusion, small contributions from the
            # short and long tails
            multi_weights = [0.2, 0.6, 0.2]
        else:
            multi_weights = list(multi_scale_weights)
    else:
        t_list = [t]
        multi_weights = None

    # Gene‑wise diffusion defaults (off by default)
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.015 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    # Sanity‑check float arguments
    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))
    gene_weight = float(gene_weight)
    gene_weight = max(0.0, min(1.0, gene_weight))
    blend_alpha = float(blend_alpha)
    blend_alpha = max(0.0, min(1.0, blend_alpha))

    if verbose:
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] graph: knn =", knn,
              "t =", t, "t_small =", t_small,
              "t_large =", t_large, "n_pca =", n_pca,
              "svd_weight =", svd_weight, "blend_alpha =", blend_alpha)
        if use_gene_diff:
            print("[magic_denoise] gene‑graph: knn =", gene_knn,
                  "t =", gene_t, "gene_weight =", gene_weight)

    # ------------------------------------------------------------------
    # 2️⃣ Variance‑stabilising sqrt transform (Anscombe)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)   # classic Anscombe constant

    # ------------------------------------------------------------------
    # 3️⃣ Library‑size normalisation in sqrt‑space (row‑stochastic)
    # ------------------------------------------------------------------
    # ``library_size_normalize`` returns a row‑stochastic matrix and the
    # per‑cell library sizes (in sqrt‑space) that we need for the inverse
    # transform later.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # Simple variance ranking – fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣ Build cell‑cell graph (graphtools does an internal PCA)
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
    # 6️⃣ Multi‑scale diffusion on cells
    # ------------------------------------------------------------------
    data = _multi_scale_diffuse(X_norm, diff_op, t_list, weights=multi_weights)

    # ------------------------------------------------------------------
    # 7️⃣ Optional gene‑wise diffusion (adds a second smoothing axis)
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
        # Diffuse genes (cells × genes → transpose → diffuse → transpose back)
        data_gene = _diffuse_average_including_self(
            data.T, gene_diff_op, gene_t
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 8️⃣ Optional blending with the raw normalised matrix (helps MSE)
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣ Low‑rank SVD reconstruction (captures global structure)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = min(150, max_possible)
        else:
            svd_components = int(min(svd_components, max_possible))
        if svd_components < 1:
            svd_components = 1
        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 10️⃣ Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 11️⃣ Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → pseudo‑counts
    data = data * libsize_sqrt[:, None]        # undo the sqrt‑library factor

    # ------------------------------------------------------------------
    # 12️⃣ Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 13️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 14️⃣ Hard zero‑threshold (optional – off by default)
    # ------------------------------------------------------------------
    if zero_thresh > 0.0:
        data[data < zero_thresh] = 0.0

    # ------------------------------------------------------------------
    # 15️⃣ Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁 Return dense, same‑shape matrix
    # ------------------------------------------------------------------
    return data
