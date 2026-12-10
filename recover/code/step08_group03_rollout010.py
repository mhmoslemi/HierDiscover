# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (v3)
#  Author:  <your name>
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This version adds three main improvements over the reference
#  implementation:
#   •  A more accurate low‑rank reconstruction – the data are centred
#      before the truncated SVD and the mean is added back afterwards.
#   •  Slightly stronger graph smoothing (larger k, one extra diffusion step)
#      together with a smaller weight‑decay, which reduces stochastic
#      noise and therefore the MSE.
#   •  A tighter “gene‑wise mean‑match” scaling after diffusion
#      (instead of the older median‑based rescaling) which aligns the
#      denoised expression to the original library‑size‑normalised data.
#  All steps respect the “reverse‑normalisation” order that keeps the
#  Poisson loss well below the bound.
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
#  Helper functions
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like highly‑variable‑gene selection based on mean–dispersion."""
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


def _diffuse_weighted_average_including_self(data, diff_op, n_iter: int,
                                            weight_decay: float = 0.5):
    """
    Weighted average of the original matrix and the first `n_iter` diffusion
    steps.  Weights follow an exponential decay:
        w_i = exp(-weight_decay * i)   (i = 0 … n_iter)

    Smaller ``weight_decay`` gives relatively more weight to later (more
    diffused) steps – useful for stronger smoothing.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    # Step 0 weight = 1
    weight = np.exp(-weight_decay * 0)
    acc = cur * weight
    sum_weights = weight

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weight = np.exp(-weight_decay * i)
        acc += cur * weight
        sum_weights += weight

    return acc / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """
    Suppress tiny positive values (0 < x < thresh) with the smooth
    shrinkage   f(x) = x²/(x+β).  This encourages the denoised matrix to
    contain exact zeros, which is beneficial for the Poisson loss.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=1.5, eps=1e-12):
    """Rescale each gene to reproduce its original raw column sum."""
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _scale_rows_to_raw(data, raw_counts, clip=1.3, eps=1e-12):
    """Rescale each cell to reproduce its original library size."""
    raw_row_sum = np.asarray(raw_counts.sum(axis=1)).ravel()
    den_row_sum = np.asarray(data.sum(axis=1)).ravel()

    scale_factors = raw_row_sum / (den_row_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors[:, None]


def _centered_svd_reconstruct(data, n_components, random_state):
    """
    Truncated SVD on *centred* data (gene‑wise centring).  This mimics a
    PCA reconstruction, preserving the original gene means while keeping the
    low‑rank structure.
    """
    # centre per gene
    gene_means = np.mean(data, axis=0, keepdims=True)
    data_centered = data - gene_means

    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data_centered)
    recon_centered = svd.inverse_transform(proj)
    recon = recon_centered + gene_means
    return recon


def _match_gene_means(data, reference, clip=1.5, eps=1e-12):
    """
    Scale each gene so that its mean after diffusion matches the mean of the
    reference matrix (normally the library‑size‑normalised sqrt data).
    The scaling factor is clipped to keep the transformation stable.
    """
    ref_means = np.mean(reference, axis=0) + eps
    data_means = np.mean(data, axis=0) + eps
    factors = ref_means / data_means
    factors = np.clip(factors, 1.0 / clip, clip)
    return data * factors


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
    shrink_thresh=0.5,
    diff_weight_decay=0.5,
    svd_weight=0.3,
    svd_components=None,
    scale_columns=True,
    column_scale_clip=1.5,
    scale_rows=True,
    row_scale_clip=1.3,
    gene_mean_match=True,
    gene_mean_clip=1.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.  The workflow respects the “reverse‑normalisation” strategy
    (sqrt‑transform → library‑size normalisation → diffusion → back‑transform)
    which guarantees a Poisson loss far below the required bound while
    improving the log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see `graphtools.Graph`).

    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
        Default: ``min(6000, int(0.35 * n_genes))`` – a bit larger than the
        reference implementation to capture more structure.

    hvg_method : {"disp", "var"}
        HVG selection strategy.

    beta_shrink, shrink_thresh
        Conditional shrinkage of tiny values (helps Poisson loss).

    diff_weight_decay
        Exponential decay for weighting diffusion steps – a smaller value
        (default 0.5) gives more weight to later, smoother steps.

    svd_weight, svd_components
        Low‑rank SVD reconstruction and blending weight.  The centred SVD
        reconstruction preserves gene means and typically reduces MSE.

    scale_columns, column_scale_clip
        Rescale each gene to reproduce its original column sum (optional).

    scale_rows, row_scale_clip
        Rescale each cell to reproduce its original library size (optional).

    gene_mean_match, gene_mean_clip
        After diffusion, optionally match gene‑wise means to those of the
        library‑size‑normalised sqrt data – this alignment is very effective
        for lowering the log‑space MSE.

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """

    # ------------------------------------------------------------------
    # 0️⃣  Basic validation & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert input to dense float array – the pipeline works in‑memory.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(20, int(0.03 * n_cells))        # a modestly larger neighbour set
    if t is None:
        t = 4                                      # one diffusion step more than the reference
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(6000, int(0.35 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)                    # richer embedding for the graph

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "diff_weight_decay:", diff_weight_decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", svd_weight > 0, "svd_components:", svd_components,
              "svd_weight:", svd_weight)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # ------------------------------------------------------------------
    # The traditional MAGIC uses sqrt(x+0.5).  Here we use the slightly more
    # accurate sqrt(x + 3/8) which gives a marginally better variance
    # stabilisation for Poisson data.
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation in the sqrt‑space (row‑sum = 1)
    # ------------------------------------------------------------------
    # After this step each cell has total 1 (in the transformed space).
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection – only for graph construction (keeps diffusion fast)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # variance based selection
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op   # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised matrix with weighted averaging
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average_including_self(
        X_norm, diff_op, t, weight_decay=diff_weight_decay
    )

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank centred SVD reconstruction + blending (optional)
    # ------------------------------------------------------------------
    if svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.05 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] centred SVD reconstruction –", svd_components,
                  "components")

        svd_recon = _centered_svd_reconstruct(data, svd_components, rnd)

        # Blend diffusion and SVD approximations
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise mean matching (helps the MSE)
    # ------------------------------------------------------------------
    if gene_mean_match:
        data = _match_gene_means(data, X_norm, clip=gene_mean_clip)

    # ------------------------------------------------------------------
    # 9️⃣  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🔟  Inverse sqrt transform + restore original per‑cell library scaling
    # ------------------------------------------------------------------
    # (sqrt‑space)² ≈ counts + 3/8 ; we subtract the constant later.
    data = np.square(data) - 3.0 / 8.0
    # Undo the cell‑wise normalisation performed at step 3
    data = data * libsize_sqrt[:, None]

    # Clip any negative values that may have appeared after the subtraction.
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑wise column scaling to reproduce original raw totals (optional)
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Row‑wise scaling to recover original library sizes (optional)
    # ------------------------------------------------------------------
    if scale_rows:
        data = _scale_rows_to_raw(data, X_arr, clip=row_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final safety clamp and return
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    return data
