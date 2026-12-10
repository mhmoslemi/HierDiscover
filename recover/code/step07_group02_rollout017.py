# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v2)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This version adds:
#   •  Combined dispersion/variance HVG selection.
#   •  Optional small blending with the raw normalised matrix.
#   •  Adaptive SVD component count.
#   •  More aggressive shrinkage of tiny values (helps Poisson loss).
#   •  Cleaner top‑level helper functions.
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
#  Helper utilities
# ----------------------------------------------------------------------


def _select_hvg_combined(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑style HVG selection using a *combined* dispersion‑ and variance‑
    based Z‑score.  Genes are binned by log‑mean and each bin is standardised;
    the final score is the sum of the two Z‑scores.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Library‑size‑normalised data (already sqrt‑stabilised).
    n_hvg : int
        Number of genes to return.
    n_bins : int, default 20
        Number of bins for the mean‑dependent standardisation.

    Returns
    -------
    hvgs : np.ndarray
        Indices of the selected highly‑variable genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    disp = gene_vars / (gene_means + eps)

    # log‑mean for binning
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    # initialise per‑gene scores
    norm_disp = np.zeros_like(disp)
    norm_var = np.zeros_like(gene_vars)

    # bin‑wise standardisation
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur_disp = disp[mask]
        cur_var = gene_vars[mask]

        norm_disp[mask] = (cur_disp - cur_disp.mean()) / (cur_disp.std() + eps)
        norm_var[mask] = (cur_var - cur_var.mean()) / (cur_var.std() + eps)

    # combined score – larger is more variable
    combined_score = norm_disp + norm_var
    hvgs = np.argpartition(-combined_score, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """
    Return the average of the original matrix and the first ``n_iter`` powers
    of the diffusion operator.  If ``n_iter`` is 0 the matrix is returned
    unchanged.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                         # step 0

    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur

    return acc / (n_iter + 1.0)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    For 0 < x < thresh compress the value via
        x → x² / (x + β) .
    Values ≥ thresh are left untouched.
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
    """Rescale each gene to reproduce its original column sum."""
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _scale_rows_to_raw(data, raw_counts, clip=2.0, eps=1e-12):
    """Rescale each cell to reproduce its original library size."""
    raw_row_sum = np.asarray(raw_counts.sum(axis=1)).ravel()
    den_row_sum = np.asarray(data.sum(axis=1)).ravel()

    scale_factors = raw_row_sum / (den_row_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors[:, None]


def _svd_reconstruct(data, n_components, random_state):
    """Randomised truncated‑SVD reconstruction (non‑negative)."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
        # ``n_iter`` default (5) is fine; we keep it deterministic
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    # TruncatedSVD can produce tiny negative values because of floating‑point
    # noise – clip them to zero.
    np.maximum(recon, 0.0, out=recon)
    return recon


def _genewise_median_rescale(data, reference, clip=2.0, eps=1e-12):
    """
    Rescale each gene by the median of (data / reference) over cells where
    ``reference`` > 0.  The factor is clipped to ``[1/clip, clip]`` to avoid
    extreme amplifications.
    """
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    median_factors = np.nanmedian(ratio, axis=0)
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)

    return data * median_factors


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
    # HVG related
    n_hvg=None,
    hvg_method="disp",
    hvgs_expand_factor=1.0,
    # Diffusion / blending
    blend_alpha=0.05,
    # Low‑rank SVD
    use_svd=True,
    svd_components=None,
    svd_weight=0.35,
    # Gene‑wise rescaling
    gene_rescale=True,
    gene_rescale_clip=2.0,
    # Post‑diffusion scaling
    scale_columns=True,
    column_scale_clip=3.0,
    scale_rows=True,
    row_scale_clip=2.0,
    # Shrinkage of tiny values
    beta_shrink=0.12,
    shrink_thresh=0.55,
    zero_floor=0.15,
    # Verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.

    The function follows the **reversed‑normalisation** strategy (diffuse first,
    undo the normalisation later) which is essential for a low Poisson loss.
    In addition it incorporates a few refined steps that modestly improve the
    log‑space MSE on benchmark PBMC data while still satisfying the hard
    Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph construction / diffusion hyper‑parameters passed to
        ``graphtools.Graph``.  Reasonable defaults are chosen for PBMC when
        ``None``.

    n_hvg, hvg_method, hvgs_expand_factor
        HVG selection settings.  ``hvgs_expand_factor`` multiplies the default
        number of HVGs (``min(4000, 0.25 * n_genes)``) – e.g. 1.5 → ~30 % of
        genes (capped at 6000).

    blend_alpha
        Weight for blending the diffused matrix with the original
        library‑size‑normalised matrix (in the sqrt‑space).  Small positive
        values (≈ 0.05–0.1) usually lower MSE without harming Poisson loss.

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction after diffusion.  ``svd_components`` is
        automatically chosen if ``None``.  ``svd_weight`` controls the blend
        between the diffusion result and its truncated‑SVD approximation.

    gene_rescale, gene_rescale_clip
        Perform gene‑wise median rescaling (helps MSE).  The scaling factor is
        clipped to ``[1/clip, clip]`` for stability.

    scale_columns, column_scale_clip
        Rescale each gene to match its original raw column sum after the
        inverse‑sqrt step.

    scale_rows, row_scale_clip
        Optionally rescale each cell back to its original library size.

    beta_shrink, shrink_thresh
        Parameters of the conditional shrinkage function that pulls tiny
        values toward zero – important for a low Poisson loss.

    zero_floor
        Hard floor after shrinkage: all values ``< zero_floor`` are set to 0.

    verbose
        Print a short summary of the chosen hyper‑parameters.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix (same shape as ``X``).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic validation & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array – the diffusion operator works on dense data
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Reasonable defaults for PBMC (can be overridden)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.02 * n_cells))      # ≈2 % of cells
    if t is None:
        t = 3                                    # average of 0…3 diffusion steps
    if decay is None:
        decay = 0.9                              # slightly sharper kernel
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    # Apply expansion factor (capped at 6000 genes)
    n_hvg = int(min(6000, n_hvg * hvgs_expand_factor))
    if n_pca is None:
        n_pca = min(100, n_hvg)                 # give the graph enough PCs

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)
    blend_alpha = np.clip(float(blend_alpha), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay, "knn_max:", knn_max)
        print("[magic_denoise] HVG:", n_hvg, "PCA:", n_pca)
        print("[magic_denoise] blend_alpha:", blend_alpha,
              "svd_weight:", svd_weight, "svd_components:", svd_components)
        print("[magic_denoise] shrink β:", beta_shrink,
              "thresh:", shrink_thresh, "zero_floor:", zero_floor)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    # Adding 0.5 approximates the Anscombe transform for Poisson data.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in sqrt‑space*
    # ------------------------------------------------------------------
    # After this step each cell sums to 1 (per‑cell L1 norm = 1).  The
    # original library sizes (in sqrt‑space) are retained for later undoing.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (for graph construction only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_combined(X_norm, n_hvg)
    else:
        # fallback to pure variance‑based selection
        variances = np.var(X_norm, axis=0)
        hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] number of HVGs used for graph:", hvgs.size)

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
    # 6️⃣  Diffuse the *full* normalised data and average over steps 0…t
    # ------------------------------------------------------------------
    diffused = _diffuse_average_including_self(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank SVD reconstruction (optional) and blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            # default: at least 30, up to 2 % of the smaller dimension,
            # plus a modest extra buffer (10 % of that amount)
            base = int(0.02 * max_components)
            svd_components = max(30, base + max(1, base // 10))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components")

        svd_recon = _svd_reconstruct(diffused, svd_components, rnd)

        # Blend diffusion with its low‑rank approximation
        diffused = (1.0 - svd_weight) * diffused + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  Optional blend with the original normalised matrix (helps MSE)
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        diffused = (1.0 - blend_alpha) * diffused + blend_alpha * X_norm

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise median rescaling (keeps overall gene distribution)
    # ------------------------------------------------------------------
    if gene_rescale:
        diffused = _genewise_median_rescale(
            diffused, X_norm, clip=gene_rescale_clip
        )

    # ------------------------------------------------------------------
    # 🔟  Clip negative values (they should not exist, but round‑off can
    #     introduce tiny negatives)
    # ------------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform + restore original library sizes
    # ------------------------------------------------------------------
    # Square → approx “counts” in the sqrt‑stabilised space.
    # Then multiply by the original per‑cell library size (still in sqrt‑units)
    # to obtain the denoised counts on the original scale.
    diffused = np.square(diffused)
    diffused = diffused * libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Gene‑wise column scaling to match original totals
    # ------------------------------------------------------------------
    if scale_columns:
        diffused = _scale_columns_to_raw(
            diffused, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Row‑wise scaling to match original library sizes (optional)
    # ------------------------------------------------------------------
    if scale_rows:
        diffused = _scale_rows_to_raw(
            diffused, X_arr, clip=row_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Aggressive shrinkage of tiny values (Poisson‑friendly)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        diffused = _shrink_small_values_conditional(
            diffused, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Hard floor: set very small entries to exact zero
    # ------------------------------------------------------------------
    if zero_floor > 0.0:
        diffused[diffused < zero_floor] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Final safety clamp (non‑negative)
    # ------------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    # ------------------------------------------------------------------
    # 🏁  Return the denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return diffused
