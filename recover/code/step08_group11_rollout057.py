# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style diffusion denoiser (self‑contained)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd
from scipy.stats import poisson as poisson_dist

# ----------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_custom(X_norm, n_hvg, low_mean_percentile=5):
    """
    Choose highly‑variable genes after discarding the lowest‑expressed tail.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed).
    n_hvg : int
        Number of genes to keep.
    low_mean_percentile : int, optional
        Percentile of mean expression below which genes are ignored.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    gene_means = X_norm.mean(axis=0)
    thresh = np.percentile(gene_means, low_mean_percentile)
    mask = gene_means > thresh
    # If filtering removes too many genes fall back to using all genes
    if mask.sum() <= n_hvg:
        variances = np.var(X_norm, axis=0)
        hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
        return hvgs

    variances = np.var(X_norm[:, mask], axis=0)
    hvgs_sel = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    hvgs = np.where(mask)[0][hvgs_sel]
    return hvgs


def _heat_diffuse(data, diff_op, t):
    """
    Approximate the matrix exponential diffusion kernel
        exp(t (P‑I)) ≈ Σ_{k=0}^t Poisson(t, k) P^k

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Normalised data to be diffused.
    diff_op : scipy.sparse.spmatrix, row‑stochastic
        Transition matrix from :class:`graphtools.Graph`.
    t : int
        Diffusion time (number of steps).

    Returns
    -------
    diffused : np.ndarray, same shape as ``data``.
    """
    # Poisson probabilities for k=0…t (they sum to ≈1)
    ks = np.arange(t + 1)
    weights = poisson_dist.pmf(ks, mu=t)
    weight_sum = weights.sum()
    if weight_sum == 0:
        weights = np.ones_like(weights) / weights.size
    else:
        weights = weights / weight_sum

    cur = data.copy()
    out = weights[0] * cur
    for i in range(1, t + 1):
        cur = diff_op.dot(cur)          # sparse‑dense multiplication
        out += weights[i] * cur
    return out


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute (I + P + … + P^n) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress entries 0 < x < `thresh` by   x → x²/(x+β) .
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


def _scale_by_gene_proportions(denoised, original, lam=1.0,
                               clip_min=0.2, clip_max=5.0):
    """
    Rescale each gene so that its total matches the original marginal.
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _scale_rows_to_target(matrix, target_row_sums,
                          clip_min=0.5, clip_max=2.0, eps=1e-12):
    """
    Scale each row to attain the supplied sums (in‑place).
    """
    cur = matrix.sum(axis=1)
    scale = np.divide(target_row_sums, cur + eps,
                      out=np.ones_like(target_row_sums), where=cur > eps)
    np.clip(scale, clip_min, clip_max, out=scale)
    matrix *= scale[:, None]
    return matrix


def _pca_reconstruct_hvg(X_norm, hvgs, n_components, random_state):
    """
    Low‑rank reconstruction of the HVG sub‑matrix using randomized SVD.
    """
    if n_components <= 0 or hvgs.size == 0:
        return np.empty((X_norm.shape[0], 0), dtype=np.float64)

    X_hvg = X_norm[:, hvgs]

    U, S, VT = randomized_svd(
        X_hvg,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer='auto',
    )
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)   # enforce non‑negativity
    return X_rec


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_hvg=None,
    random_state=None,
    n_jobs=2,
    blend_alpha=0.9,
    beta_shrink=0.10,
    shrink_thresh=1.0,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.25,
    gene_scale_clip_max=5.0,
    per_cell_scaling=True,
    cell_scal_clip_min=0.5,
    cell_scal_clip_max=2.0,
    pca_hvg_weight=0.2,
    pca_hvg_n_components=30,
    cumulative=False,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style diffusion denoiser.

    The pipeline follows the *reverse‑normalisation* principle
    (diffuse in √‑space, then revert) and adds:
        * heat‑kernel diffusion (Poisson‑weighted sum of powers)
        * a more robust HVG selection
        * exact inverse of the √‑transform (‑0.5 offset)
        * lighter PCA‑augmentation (HVG‑only, lower weight)
        * stronger shrinkage of tiny positive values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_hvg, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`. Reasonable defaults are chosen.

    blend_alpha : float in [0, 1] (default 0.9)
        Weight of the diffused matrix when blended with the raw normalised one.

    beta_shrink, shrink_thresh :
        Parameters for the conditional small‑value shrinkage.

    cumulative : bool, default False
        If True, uses the original cumulative‑average diffusion; otherwise
        the heat‑kernel approximation is used (recommended).

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters for the gene‑wise proportion scaling step.

    pca_hvg_weight : float in [0, 1] (default 0.2)
        Fraction of the HVG‑only PCA reconstruction mixed into the diffusion
        output. ``0`` disables this augmentation.

    pca_hvg_n_components : int (default 30)
        Number of singular vectors kept for the HVG low‑rank reconstruction.

    per_cell_scaling : bool, default True
        After the inverse √‑transform, force each cell’s total count to equal
        the original library size (with optional clipping).

    cell_scal_clip_min, cell_scal_clip_max :
        Minimum / maximum allowed per‑cell scaling factors when
        ``per_cell_scaling`` is enabled.

    verbose : bool, default ``False``
        Print progress information when set.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float non‑negative denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic sanity checks and defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # densify early – all downstream steps need a dense view
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 5  # reasonable default for PBMC

    if n_hvg is None:
        n_hvg = min(6000, int(0.35 * n_genes))

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, n_hvg={n_hvg}, blend_alpha={blend_alpha}")

    # --------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows sum to 1)
    # --------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # (cells, genes)

    # --------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only)
    # --------------------------------------------------------------
    hvgs = _select_hvg_custom(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (graphtools)
    # --------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_hvg if hvgs.size > n_hvg else None,
        knn=knn,
        knn_max=knn * 5,
        decay=0.30,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the normalised matrix
    # --------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            diffused = _heat_diffuse(X_norm, diff_op, t)
    else:
        diffused = X_norm.copy()

    # --------------------------------------------------------------
    # 6️⃣  Blend diffusion with raw normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        blended = diffused

    # --------------------------------------------------------------
    # 7️⃣  Optional HVG‑only PCA low‑rank augmentation
    # --------------------------------------------------------------
    if pca_hvg_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp_hvg = min(pca_hvg_n_components, max_possible)
        if n_comp_hvg > 0:
            if verbose:
                print("[magic_denoise] HVG‑PCA reconstruction with",
                      n_comp_hvg, "components")
            pca_hvg_rec = _pca_reconstruct_hvg(X_norm, hvgs,
                                               n_comp_hvg,
                                               random_state=rnd)
            # blend the HVG‑specific low‑rank signal
            blended[:, hvgs] = ((1.0 - pca_hvg_weight) * blended[:, hvgs] +
                               pca_hvg_weight * pca_hvg_rec)

    # --------------------------------------------------------------
    # 8️⃣  Inverse √‑transform → (approx.) counts, keep the ‑0.5 offset
    # --------------------------------------------------------------
    # First return to sqrt‑space with original per‑cell magnitude
    sqrt_counts = blended * libsize_sqrt[:, None]
    # Exact inverse of sqrt(x+0.5) → x = (sqrt_counts)^2 - 0.5
    data = np.square(sqrt_counts) - 0.5
    np.maximum(data, 0, out=data)   # clip any negative artefacts

    # --------------------------------------------------------------
    # 9️⃣  Gene‑wise proportion scaling (keeps global gene distribution)
    # --------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # --------------------------------------------------------------
    # 1️⃣0️⃣  Per‑cell library re‑scaling (rows → original sums)
    # --------------------------------------------------------------
    if per_cell_scaling:
        if verbose:
            print("[magic_denoise] applying per‑cell library re‑scaling")
        target_row_sums = X_arr.sum(axis=1).astype(np.float64)
        data = _scale_rows_to_target(
            matrix=data,
            target_row_sums=target_row_sums,
            clip_min=cell_scal_clip_min,
            clip_max=cell_scal_clip_max,
        )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Conditional shrinkage of very small values (helps Poisson)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(
            data,
            beta_shrink,
            shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # --------------------------------------------------------------
    # ✅  Return denoised matrix (dense ndarray, same shape as input)
    # --------------------------------------------------------------
    return data
