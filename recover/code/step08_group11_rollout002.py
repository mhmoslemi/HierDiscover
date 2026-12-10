# ----------------------------------------------------------------------
#  Improved MAGIC‑style diffusion denoiser (self‑contained)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
import scanpy as sc
import anndata
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_scanpy(X_raw, n_hvg, random_state=None):
    """
    Select highly‑variable genes using Scanpy's Seurat‑style method.

    Parameters
    ----------
    X_raw : np.ndarray, shape (n_cells, n_genes)
        Raw integer count matrix.
    n_hvg : int
        Number of genes to keep.
    random_state : np.random.RandomState, optional
        Seed for reproducibility (Scanpy does not use it, but we keep the arg).

    Returns
    -------
    hvgs : np.ndarray of int
        Column indices of the selected genes.
    """
    # Build a temporary AnnData object
    adata = anndata.AnnData(X=X_raw.copy())
    # Normalise to 10 000 reads per cell and log1p (standard Scanpy recipe)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    # Highly‑variable gene selection (Seurat flavour)
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_hvg,
        flavor="seurat",
        subset=False,
        batch_key=None,
        layer=None,
        inplace=True,
    )
    hvgs = np.where(adata.var["highly_variable"])[0]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Classic cumulative diffusion – simple arithmetic mean of the first
    (n_iter + 1) diffusion powers.

    Returns
    -------
    avg : np.ndarray, same shape as ``data``
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _weighted_cumulative_diffuse(data, diff_op, n_iter, decay=0.9):
    """
    Weighted cumulative diffusion: step ``i`` receives weight ``decay**i``.
    This keeps the early (more local) steps more important while still
    benefiting from later smoothing.

    Parameters
    ----------
    data : np.ndarray
    diff_op : scipy.sparse.csr_matrix
    n_iter : int
        Number of diffusion steps (t).
    decay : float, default 0.9
        Exponential decay factor for the weighting.

    Returns
    -------
    avg : np.ndarray
    """
    accum = np.zeros_like(data, dtype=np.float64)
    cur = data
    weight = 1.0
    total_weight = 0.0
    for i in range(n_iter + 1):
        accum += weight * cur
        total_weight += weight
        if i < n_iter:
            cur = diff_op.dot(cur)
        weight *= decay
    return accum / total_weight


def _shrink_small_values_conditional(X, beta, thresh=0.8):
    """
    Shrink strictly positive entries smaller than ``thresh`` with the
    smooth function  x → x²/(x+β).  Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength (larger → stronger).
    thresh : float, optional
        Upper bound for the “small” regime.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    # mask for tiny positive entries
    small_mask = (X > 0) & (X < thresh)
    out = X.copy()
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    # ensure we never create negative numbers (numeric safety)
    np.maximum(out, 0, out=out)
    return out


def _scale_by_gene_proportions(denoised, original, lam=1.0,
                               clip_min=0.25, clip_max=5.0):
    """
    Rescale each gene so that its total count matches the original marginal.

    The regulariser ``lam`` prevents division‑by‑zero; the clipping limits
    avoid extreme amplification of very low‑expressed genes.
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
    Scale each cell (row) so that its total equals the provided target.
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
    Returns a non‑negative reconstruction of shape (n_cells, len(hvgs)).
    """
    if n_components <= 0 or hvgs.size == 0:
        return np.empty((X_norm.shape[0], 0), dtype=np.float64)

    X_hvg = X_norm[:, hvgs]
    from sklearn.utils.extmath import randomized_svd

    U, S, VT = randomized_svd(
        X_hvg,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer='auto',
    )
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)
    return X_rec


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
    weight_decay=0.9,
    use_weighted_cumulative=True,
    blend_alpha=0.80,
    beta_shrink=0.25,
    shrink_thresh=0.8,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.25,
    gene_scale_clip_max=5.0,
    pca_hvg_weight=0.20,
    pca_hvg_n_components=30,
    per_cell_scaling=True,
    cell_scal_clip_min=0.5,
    cell_scal_clip_max=2.0,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style diffusion denoiser for scRNA‑seq count matrices.

    The algorithm follows the “reverse‑normalisation” workflow:
        1. √‑variance‑stabilising transform (Anscombe).
        2. Row‑wise library‑size normalisation in √‑space.
        3. Build a k‑NN graph on HVGs (selected with Scanpy).
        4. Diffuse the *full* normalised matrix using a weighted‑cumulative
           operator (or the classic cumulative average).
        5. Blend diffusion with the raw normalised matrix.
        6. (Optional) low‑rank PCA reconstruction on HVGs and blend it in.
        7. Inverse square‑root transform → approximate counts.
        8. Gene‑wise marginal scaling → match original gene totals.
        9. Per‑cell scaling → restore original library sizes.
        10. Conditional shrinkage of very small positive entries
            (helps the Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`.  Reasonable defaults are chosen.

    n_hvg : int or None, default ``None``
        Number of highly‑variable genes for graph construction.  If ``None``
        the routine selects ``min(6000, 0.35·n_genes)`` genes.

    weight_decay : float ∈ (0,1)
        Exponential decay factor for the weighted cumulative diffusion
        (only used when ``use_weighted_cumulative=True``).

    use_weighted_cumulative : bool
        If ``True`` uses the weighted‑average diffusion; otherwise the plain
        cumulative average (as in original MAGIC).

    blend_alpha : float ∈ [0,1]
        Weight of the diffused matrix when blended with the raw normalised
        matrix (``1`` → pure diffusion).

    beta_shrink, shrink_thresh :
        Parameters for the conditional small‑value shrinkage.

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Settings for the gene‑wise proportion scaling step.

    pca_hvg_weight : float ∈ [0,1]
        Fraction of the HVG‑only PCA reconstruction mixed into the
        diffusion output. ``0`` disables the HVG‑PCA augmentation.

    pca_hvg_n_components : int
        Number of singular vectors kept for the HVG low‑rank reconstruction.

    per_cell_scaling, cell_scal_clip_min, cell_scal_clip_max :
        Settings for the per‑cell library re‑scaling step.

    verbose : bool, default ``False``
        Print progress information when set.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float non‑negative denoised count‑like matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic sanity checks and defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # densify early – downstream steps need a dense view
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    if knn is None:
        # a modest neighbourhood size that works well for PBMC‑scale data
        knn = max(10, int(0.015 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 4  # a bit smaller than the original default (5)

    if decay is None:
        decay = 0.30  # sharper kernel → more local smoothing

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.35 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    # sanity checks for new params
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if not (0.0 <= weight_decay < 1.0):
        raise ValueError("weight_decay must be in [0,1)")
    if not (0.0 <= pca_hvg_weight <= 1.0):
        raise ValueError("pca_hvg_weight must be between 0 and 1")

    if verbose:
        print("[magic_denoise] dataset shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}, blend_alpha={blend_alpha}")

    # --------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 2️⃣  Row‑wise library‑size normalisation in √‑space (rows sum to 1)
    # --------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]

    # --------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only) – Scanpy's method
    # --------------------------------------------------------------
    hvgs = _select_hvg_scanpy(X_arr, n_hvg, random_state=rnd)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "high‑var genes for graph")

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (graphtools)
    # --------------------------------------------------------------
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised matrix (weighted or plain)
    # --------------------------------------------------------------
    if t > 0:
        if use_weighted_cumulative:
            diffused = _weighted_cumulative_diffuse(X_norm, diff_op, t, decay=weight_decay)
        else:
            diffused = _cumulative_diffuse(X_norm, diff_op, t)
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
    # 7️⃣  Optional HVG‑only low‑rank PCA augmentation
    # --------------------------------------------------------------
    if pca_hvg_weight > 0.0 and hvgs.size > 0:
        # how many components can we realistically keep?
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp_hvg = min(pca_hvg_n_components, max_possible)
        if n_comp_hvg > 0:
            if verbose:
                print("[magic_denoise] HVG‑PCA reconstruction:", n_comp_hvg, "components")
            pca_hvg_rec = _pca_reconstruct_hvg(X_norm, hvgs,
                                               n_comp_hvg, random_state=rnd)
            # blend the low‑rank signal only on the HVG columns
            blended[:, hvgs] = (
                (1.0 - pca_hvg_weight) * blended[:, hvgs] +
                pca_hvg_weight * pca_hvg_rec
            )

    # --------------------------------------------------------------
    # 8️⃣  Inverse √‑transform → (approx.) counts and restore per‑cell library factor
    # --------------------------------------------------------------
    data = np.square(blended)                      # back to count‑like space
    data = data * libsize_sqrt[:, None]            # re‑apply per‑cell library factor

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
    # 🔟  Per‑cell library re‑scaling (rows → original sums)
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
    # 1️⃣1️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage (β={:.3f}, thresh={})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data,
                                                beta_shrink,
                                                shrink_thresh)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Final safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # --------------------------------------------------------------
    # ✅  Return denoised matrix (dense ndarray, same shape as input)
    # --------------------------------------------------------------
    return data
