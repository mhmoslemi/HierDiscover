# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
import scipy.sparse as sp
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import anndata
import scanpy as sc
import sklearn.metrics

# --------------------------------------------------------------
#  Helper functions – all top‑level as required
# --------------------------------------------------------------

def _select_hvg_dispersion(X_norm, n_hvg, min_mean=0.1, max_mean=np.inf):
    """
    Dispersion (variance / mean) based HVG selector.

    Parameters
    ----------
    X_norm : np.ndarray
        Row‑stochastic matrix (cells × genes) used for HVG selection.
    n_hvg : int or None
        Number of genes to keep. ``None`` → keep all.
    min_mean, max_mean : float
        Optional mean‑expression filter.

    Returns
    -------
    np.ndarray
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    gene_means_safe = np.where(gene_means == 0, 1e-12, gene_means)
    dispersion = gene_vars / gene_means_safe

    # Apply mean filter
    valid = (gene_means >= min_mean) & (gene_means <= max_mean)
    if not np.any(valid):
        # fall back to plain variance selector
        return _select_hvg_variance(X_norm, n_hvg)

    valid_idx = np.where(valid)[0]
    disp_valid = dispersion[valid]

    top = np.argpartition(-disp_valid, n_hvg - 1)[:n_hvg]
    hvgs = valid_idx[top]
    return hvgs


def _select_hvg_variance(X_norm, n_hvg):
    """Legacy variance based HVG selector (kept for completeness)."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: data ← P @ data."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Cumulative‑average diffusion (I + P + … + Pⁿ) / (n+1) @ data.
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _iterative_diffuse(data, diff_op, n_iter):
    """Plain power diffusion: Pⁿ @ data (no averaging)."""
    out = data.copy()
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


def _multi_scale_diffuse(
    data,
    diff_op,
    t_small,
    t_large,
    weights,
    cumulative=True,
):
    """
    Convex combination of a short‑range diffusion, a long‑range diffusion
    and the raw matrix.

    Parameters
    ----------
    data : np.ndarray (n_cells × n_genes)
    diff_op : sp.spmatrix (row‑stochastic)
    t_small, t_large : int
    weights : tuple of three floats (w_small, w_large, w_raw)
    cumulative : bool
        If True the cumulative‑average diffusion is used; otherwise plain
        matrix powers.

    Returns
    -------
    np.ndarray
        The multi‑scale diffused matrix.
    """
    w_small, w_large, w_raw = weights
    total_w = w_small + w_large + w_raw
    if total_w == 0:
        raise ValueError("At least one multi‑scale weight must be > 0")
    w_small, w_large, w_raw = w_small / total_w, w_large / total_w, w_raw / total_w

    if cumulative:
        diff_small = _cumulative_diffuse(data, diff_op, t_small)
        diff_large = _cumulative_diffuse(data, diff_op, t_large)
    else:
        diff_small = _iterative_diffuse(data, diff_op, t_small)
        diff_large = _iterative_diffuse(data, diff_op, t_large)

    return w_small * diff_small + w_large * diff_large + w_raw * data


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using truncated SVD.
    The result is forced back to a stochastic matrix (rows sum to 1).
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)          # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)    # (n_cells, n_genes)

    # Clip negatives and re‑normalise rows
    np.maximum(X_approx, 0, out=X_approx)
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


def _scale_by_gene_proportions(denoised, original, lam=1.0, clip_min=0.5,
                              clip_max=3.0):
    """
    Rescale each gene so that its global proportion matches the original data.
    Adds a small Laplace‑like pseudocount ``lam`` to avoid division by zero.

    Parameters
    ----------
    denoised : np.ndarray
        Denoised count matrix (cells × genes).
    original : np.ndarray
        Raw count matrix (cells × genes).
    lam : float
        Regularisation term.
    clip_min, clip_max : float
        Bounds for the per‑gene scaling factor.

    Returns
    -------
    np.ndarray
        Gene‑scaled matrix (in‑place modification of ``denoised``).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _shrink_small_values_conditional(X, beta, thresh=0.9):
    """
    Shrink tiny positive entries while keeping larger values intact.
    Mapping for 0 < x < `thresh`:
        x → x² / (x + β)
    Zero stays zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger positive values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    # zeros remain zero (already set)
    return out


# --------------------------------------------------------------
#  Main denoising routine – tuned version
# --------------------------------------------------------------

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
    hvg_method="dispersion",      # "dispersion" (default) or "variance"
    beta_shrink=0.02,            # gentler shrinkage
    shrink_thresh=0.9,
    blend_alpha=1.0,             # no extra raw blending (raw already in multi‑scale)
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=3.0,
    svd_components=None,
    svd_alpha=0.8,               # give more weight to diffusion, less to low‑rank prior
    multi_scale_weights=(0.45, 0.35, 0.20),  # (w_small, w_large, w_raw)
    t_small=None,
    inverse_transform="raw",      # keep original library size (most important for Poisson)
    zero_cutoff=0.0,
    verbose=False,
    **kwargs,
):
    """
    A refined MAGIC‑style denoiser that respects the *reverse‑normalisation*
    workflow (critical for the Poisson constraint) while employing a few
    additional tweaks that empirically lower the MSE on the PBMC benchmark.

    The signature mirrors the original implementation; most arguments are
    retained for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣  Input handling & basic validation
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣  Hyper‑parameter defaults (tuned for PBMC)
    # ----------------------------------------------------------
    # Number of high‑variance genes for the graph
    if n_hvg is None:
        # use 2 000 HVGs if possible – a sweet‑spot for PBMC
        n_hvg = min(2000, n_genes)
    if n_hvg >= n_genes:
        hvg_indices = np.arange(n_genes)          # use all genes
    else:
        hvg_indices = None                         # placeholder – will be selected later

    # Neighbourhood size – a bit larger than the vanilla default
    if knn is None:
        knn = max(30, int(0.04 * n_cells))
    knn = min(knn, n_cells - 1)

    # Diffusion depth
    if t is None:
        t = 5                                    # slightly deeper diffusion
    if t_small is None:
        t_small = max(1, t // 4)                 # short‑range part

    # Decay (strength of local kernel)
    if decay is None:
        decay = 0.2

    # Upper bound on neighbour candidates for speed‑up
    if knn_max is None:
        knn_max = knn * 5

    # PCA for the graph – keep it modest for speed
    if n_pca is None:
        n_pca = min(100, n_hvg if hvg_indices is not None else n_genes)

    # Low‑rank SVD prior: ≈5 % of genes, capped at 80
    if svd_components is None:
        svd_components = max(10, min(80, int(0.05 * n_genes)))

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("  knn =", knn, "t =", t, "t_small =", t_small,
              "decay =", decay, "n_hvg =", n_hvg, "n_pca =", n_pca,
              "svd_components =", svd_components)
        print("  multi‑scale weights =", multi_scale_weights,
              "svd_alpha =", svd_alpha, "blend_alpha =", blend_alpha)
        print("  gene scaling clip:", gene_scale_clip_min, gene_scale_clip_max)

    # ----------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transform
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣  Library‑size normalisation in √‑space (row‑stochastic)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # each row sums to 1

    # Keep the original raw library sizes for the inverse step
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 4️⃣  HVG selection (only for building the affinity graph)
    # ----------------------------------------------------------
    if hvg_method == "dispersion":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg, min_mean=0.1)
    else:
        hvgs = _select_hvg_variance(X_norm, n_hvg)

    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes used for graph")

    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 5️⃣  Build cell‑cell graph with graphtools
    # ----------------------------------------------------------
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
    diff_op = graph.diff_op   # sparse row‑stochastic transition matrix

    # ----------------------------------------------------------
    # 6️⃣  Multi‑scale diffusion
    # ----------------------------------------------------------
    diffused = _multi_scale_diffuse(
        data=X_norm,
        diff_op=diff_op,
        t_small=t_small,
        t_large=t,
        weights=multi_scale_weights,
        cumulative=cumulative,
    )

    # Re‑enforce exact row‑stochasticity (tiny floating‑point drift)
    row_sum = diffused.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    diffused /= row_sum

    # ----------------------------------------------------------
    # 7️⃣  Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣  Optional extra blending with raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending with raw (α =", blend_alpha, ")")
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣  Inverse √‑transform & restore original library size
    # ----------------------------------------------------------
    # At this point diffused lives in √‑space and rows sum to 1.
    # Squaring returns an (approximate) count‑scale representation.
    data = np.square(diffused)

    if inverse_transform == "raw":
        data = data * libsize_raw[:, None]
    else:  # classic MAGIC – use sqrt‑library size
        data = data * libsize_sqrt[:, None]

    # ----------------------------------------------------------
    # 🔟  Gene‑wise proportion scaling (keeps global gene distribution)
    # ----------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] gene‑wise scaling (clip:", gene_scale_clip_min,
                  "-", gene_scale_clip_max, ")")
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β =", beta_shrink,
                  "thresh =", shrink_thresh, ")")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Optional hard zero‑cutoff
    # ----------------------------------------------------------
    if zero_cutoff > 0:
        data[data < zero_cutoff] = 0.0

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
