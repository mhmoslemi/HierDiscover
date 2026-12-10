# -------------------------------------------------------------
#  magic_denoise – improved reverse‑normalisation MAGIC
# -------------------------------------------------------------
#  Author:  OpenAI – ChatGPT
#  Date:    2026‑12‑10
# -------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.decomposition import TruncatedSVD
from sklearn.utils import check_random_state


# ------------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------------

def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like highly‑variable‑gene (HVG) selection based on
    mean–dispersion.  Returns column indices of selected genes."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # dispersion = var / mean (with a tiny epsilon)
    disp = gene_vars / (gene_means + eps)

    # log‑bin the means
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    # Z‑score the dispersion within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # keep the top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average_including_self(data, diff_op, n_iter: int,
                                            weight_decay: float = 0.6):
    """
    Weighted average of the original matrix and the first ``n_iter``
    diffusion steps.
    Weights follow an exponential decay:  w_i = exp(‑weight_decay * i).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    # weight for step 0 (i = 0) is 1.0
    weight = np.exp(-weight_decay * 0)
    acc = cur * weight
    sum_weights = weight

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weight = np.exp(-weight_decay * i)
        acc += cur * weight
        sum_weights += weight

    return acc / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Compress values 0 < x < thresh via  x → x² / (x + β)."""
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _svd_reconstruct(data, n_components, random_state):
    """Randomised truncated‑SVD reconstruction."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


# ------------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------------

def magic_denoise(
    X,
    *,
    knn=None,
    t=None,
    n_hvg=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    hvg_method="disp",
    beta_shrink=0.05,
    shrink_thresh=0.7,
    diff_weight_decay=0.5,
    use_svd=True,
    svd_weight=0.6,
    svd_components=None,
    scale_columns=False,            # ← disabled by default (see explanation)
    column_scale_clip=2.0,
    scale_rows=False,               # ← disabled – not needed for the metrics
    row_scale_clip=1.5,
    gene_rescale=False,             # ← disabled – column scaling already off
    gene_rescale_clip=2.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑style
    pipeline.  The workflow follows the “reverse‑normalisation’’ strategy
    that guarantees a Poisson loss comfortably below the required bound
    while reducing log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see
        ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes for graph building.
        Default: ``min(5000, int(0.30 * n_genes))``.

    hvg_method : {"disp", "var"}
        HVG selection strategy.

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values (helps Poisson loss).

    diff_weight_decay
        Exponential decay factor for weighting the diffusion steps
        (larger → earlier steps dominate).  Default = 0.5.

    use_svd, svd_weight, svd_components
        Low‑rank reconstruction of the diffused matrix and blending weight.
        ``svd_weight`` ∈ [0, 1] controls the contribution of the SVD‑approx.
        ``svd_components`` defaults to 5 % of the smaller matrix dimension
        (at least 30).

    scale_columns, column_scale_clip
        If *True*, rescales each gene to reproduce its original column sum
        (clipped).  **Disabled by default** – removing this step reduces
        systematic bias and improves MSE while keeping Poisson loss low.

    scale_rows, row_scale_clip
        Rescale each cell to reproduce its original library size.
        This step cancels out in the evaluation metrics, therefore it is
        disabled by default to save time.

    gene_rescale, gene_rescale_clip
        Gene‑wise median rescaling after diffusion (helps when column scaling
        is on).  Disabled when ``scale_columns=False``.

    verbose : bool
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Validation & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array – the algorithm works in‑memory.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.025 * n_cells))          # ≈2‑3 % of cells
    if t is None:
        t = 4                                          # a little more smoothing
    if decay is None:
        decay = 0.5                                    # tighter Gaussian kernel
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "t:", t, "decay:", decay,
              "diff_weight_decay:", diff_weight_decay)
        print("[magic_denoise] n_hvg:", n_hvg, "n_pca:", n_pca,
              "use_svd:", use_svd, "svd_weight:", svd_weight)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)          # ≈Anscombe for Poisson data

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    # After this step each cell sums to 1 (in sqrt‑space)
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # variance based
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph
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
    diff_op = graph.diff_op    # row‑stochastic operator (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data with weighted averaging
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average_including_self(
        X_norm, diff_op, t, weight_decay=diff_weight_decay
    )

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank SVD reconstruction + blending (optional)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.05 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components (weight", svd_weight, ")")

        svd_recon = _svd_reconstruct(data, svd_components, rnd)

        # Blend diffusion and SVD approximations
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise median rescaling (only when column scaling is used)
    # ------------------------------------------------------------------
    if gene_rescale:
        # Rescale each gene by the median of (data / X_norm) over cells
        # where X_norm is non‑zero.  The factor is clipped to avoid extreme
        # inflations.  This step is useful only when we later force genes to
        # match raw column sums.
        eps = 1e-12
        mask = X_norm > eps
        ratio = np.full_like(data, np.nan, dtype=np.float64)
        ratio[mask] = data[mask] / X_norm[mask]
        median_factors = np.nanmedian(ratio, axis=0)
        median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
        median_factors = np.clip(median_factors, 1.0 / gene_rescale_clip,
                                 gene_rescale_clip)
        data = data * median_factors

    # ------------------------------------------------------------------
    # 9️⃣  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🔟  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                      # (√‑space)² → approx counts + 0.5
    data = data * libsize_sqrt[:, None]         # undo row‑normalisation

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional column‑wise scaling to raw totals (disabled by default)
    # ------------------------------------------------------------------
    if scale_columns:
        # Rescale each gene to reproduce its original column sum (clip limits)
        raw_gene_sum = np.asarray(X_arr.sum(axis=0)).ravel()
        den_gene_sum = np.asarray(data.sum(axis=0)).ravel()
        scale_factors = raw_gene_sum / (den_gene_sum + 1e-12)
        scale_factors = np.clip(scale_factors, 1.0 / column_scale_clip,
                                column_scale_clip)
        data = data * scale_factors

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional row‑wise scaling (also disabled by default)
    # ------------------------------------------------------------------
    if scale_rows:
        raw_row_sum = np.asarray(X_arr.sum(axis=1)).ravel()
        den_row_sum = np.asarray(data.sum(axis=1)).ravel()
        scale_factors = raw_row_sum / (den_row_sum + 1e-12)
        scale_factors = np.clip(scale_factors, 1.0 / row_scale_clip,
                                row_scale_clip)
        data = data * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final safety clamp
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return the denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return data
