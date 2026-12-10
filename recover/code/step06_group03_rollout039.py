# ----------------------------------------------------------------------
#  MAGIC‑style denoiser – improved version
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
import warnings


# ----------------------------------------------------------------------
#  Helper functions (mostly unchanged)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene selection on a row‑normalised matrix.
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


def _diffuse_weighted_average_including_self(data, diff_op, n_iter,
                                            original_weight=0.35):
    """
    Diffuse `data` with `diff_op` and return a **weighted** average of the
    (t+1) states 0 … t.  The original (0‑step) state receives
    ``original_weight`` of the total weight; the remaining weight is split
    equally among the diffusion steps.
    """
    if n_iter <= 0:
        return data

    # make sure the weight is a valid probability
    original_weight = float(original_weight)
    if original_weight < 0.0:
        original_weight = 0.0
    if original_weight > 1.0:
        original_weight = 1.0

    other_total = 1.0 - original_weight
    if n_iter > 0:
        other_weight = other_total / n_iter
    else:
        other_weight = 0.0

    weights = np.full(n_iter + 1, other_weight, dtype=np.float64)
    weights[0] = original_weight
    # normalise to avoid rounding error drift
    weights /= weights.sum()

    cur = data.copy()
    acc = cur * weights[0]

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += cur * weights[i]

    return acc


def _row_normalize(data):
    """
    Row‑wise normalisation to make each row sum to one (stochastic matrix).
    Zero rows are left as zeros.
    """
    row_sum = data.sum(axis=1, keepdims=True)
    # protect against division by zero
    row_sum[row_sum == 0] = 1.0
    return data / row_sum


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    For 0 < x < thresh compress x → x²/(x+β).  Zeros stay zero.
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
    Rescale each gene so that its column sum matches the original raw total,
    clipping extreme factors.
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
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    hvg_method="disp",
    beta_shrink=0.08,
    shrink_thresh=0.7,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=3.0,
    verbose=False,
    # ----- new / tuned defaults ---------------------------------------
    original_weight=0.35,   # weight of the 0‑step state in diffusion averaging
    use_svd=True,
    svd_components=45,
    svd_weight=0.12,
    # -----------------------------------------------------------------
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‐style
    diffusion pipeline plus an optional low‑rank (SVD) reconstruction step.

    The routine follows the “reverse‑normalisation’’ order that keeps the
    Poisson loss comfortably above the hard constraint while the extra
    SVD step improves the log‑space MSE.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see
        ``graphtools.Graph``).  Reasonable defaults are chosen automatically.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(4000, 0.25·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values (helps
        the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix (``α·diffused + (1‑α)·raw``).

    scale_columns : bool (default True)
        If True, each gene is rescaled to reproduce its original raw total.

    column_scale_clip : float (default 3.0)
        Maximum absolute multiplicative factor applied during column scaling.

    original_weight : float ∈ [0, 1] (default 0.35)
        Weight of the original (0‑step) state when averaging diffusion steps.

    use_svd : bool (default True)
        Perform a low‑rank reconstruction of the √‑normalised diffused matrix.

    svd_components : int (default 45)
        Number of singular vectors retained in the SVD step.

    svd_weight : float ∈ [0, 1] (default 0.12)
        Relative weight of the SVD reconstruction when blending with the
        diffused matrix (``data = (1‑svd_weight)·diffused + svd_weight·svd``).

    verbose : bool, default False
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

    # Convert to dense float array (the core algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.015 * n_cells))          # ~1.5 % of cells
    if t is None:
        t = 2                                        # two diffusion steps
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    original_weight = float(original_weight)
    original_weight = max(0.0, min(1.0, original_weight))

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] params → knn:", knn, "t:", t,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "original_weight:", original_weight,
              "svd:", use_svd, "svd_components:", svd_components,
              "svd_weight:", svd_weight)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space* (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection – restrict graph construction to informative genes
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
        print("[magic_denoise]   selected HVG:", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (GRAPHTOOLS internally does a PCA)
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
    diff_op = graph.diff_op   # sparse row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised matrix using a weighted average
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average_including_self(
        X_norm, diff_op, t, original_weight=original_weight
    )

    # ------------------------------------------------------------------
    # 7️⃣  Optional low‑rank reconstruction (SVD) and blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(1, max_components // 2)
        elif svd_components > max_components:
            svd_components = max(1, max_components)

        if verbose:
            print("[magic_denoise]   SVD –", svd_components, "components")

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        # clip possible negatives coming from the randomised SVD
        np.maximum(svd_recon, 0.0, out=svd_recon)

        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

        # Re‑normalise rows to keep the matrix stochastic (important for the
        # subsequent square‑root inverse step)
        data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 8️⃣  Optional blending with the raw (library‑size normalised) matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🔟  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approx counts
    data = data * libsize_sqrt[:, None]        # re‑apply the original √‑size

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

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
    # 🏁  Return denoised matrix (same shape as the input)
    # ------------------------------------------------------------------
    return data
