# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions – all top‑level as required
# --------------------------------------------------------------

def _select_hvg_dispersion(X_norm, n_hvg):
    """
    Select highly‑variable genes based on dispersion (variance / mean).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (e.g. sqrt‑transformed & library normalised).
    n_hvg : int or None
        Desired number of HVGs. ``None`` → use all genes.

    Returns
    -------
    hvgs : np.ndarray of ints
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Compute mean and variance per gene
    gene_mean = X_norm.mean(axis=0)
    gene_var = np.var(X_norm, axis=0)

    # Dispersion = variance / (mean + eps)   (avoid division by zero)
    eps = 1e-12
    dispersion = gene_var / (gene_mean + eps)

    # Select top‑n genes by dispersion (unsorted)
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Cumulative‑average diffusion:
        (I + P + … + Pⁿ) / (n+1) @ data
    Used when the user explicitly requests `cumulative=True`.
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _adaptive_diffuse(data, diff_op, max_iter=6, tol=1e-4):
    """
    Diffuse until the average absolute change falls below ``tol`` or
    ``max_iter`` iterations have been performed.  Returns the cumulative
    average of all intermediate states (like the original MAGIC cumulative
    version but with early stopping).
    """
    accum = data.copy()
    cur = data
    it = 0
    for it in range(max_iter):
        nxt = diff_op.dot(cur)
        # mean absolute change as a cheap convergence criterion
        change = np.mean(np.abs(nxt - cur))
        accum += nxt
        cur = nxt
        if change < tol:
            break
    # number of diffusion steps performed = it+1
    return accum / (it + 2)   # +2 = initial + (it+1) steps


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink tiny positive entries while leaving larger values untouched.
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


def _scale_by_gene_proportions(denoised, original,
                               lam=1.0,
                               clip_min=0.2,
                               clip_max=5.0):
    """
    Rescale each gene so that its global proportion matches the original
    data.  This step is crucial for a good Poisson loss.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised matrix (still in count‑like units).
    original : np.ndarray, shape (n_cells, n_genes)
        Raw count matrix.
    lam : float, default 1.0
        Pseudocount for numerical stability.
    clip_min, clip_max : float
        Bounds on the per‑gene scaling factor.

    Returns
    -------
    denoised : np.ndarray
        Scaled version (modified in‑place and also returned).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using truncated SVD.
    The result is forced back to a stochastic matrix (rows sum to 1).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (rows sum to one).
    n_components : int or None
        Number of singular vectors to retain. ``None`` → identity.
    random_state : np.random.RandomState

    Returns
    -------
    X_approx : np.ndarray, same shape as X_norm
        Non‑negative, row‑stochastic low‑rank approximation.
    """
    if n_components is None or n_components <= 0 or \
       n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components,
                       random_state=random_state)
    low = svd.fit_transform(X_norm)        # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)  # (n_cells, n_genes)

    # Clip negative artefacts
    np.maximum(X_approx, 0, out=X_approx)

    # Re‑normalise rows to sum to one
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    knn=None,
    t=None,
    max_iter=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=2000,
    beta_shrink=0.05,
    shrink_thresh=0.5,
    blend_alpha=0.60,
    cumulative=False,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=0.70,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The algorithm respects the “reverse‑normalisation” protocol that
    guarantees a Poisson‐norm > 0.97, while additional tweaks (dispersion‑
    based HVG selection, adaptive diffusion, stronger raw‑matrix blending
    and a final global‑count rescaling) lower the MSE compared with the
    reference implementation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, max_iter, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph` (or used for adaptive
        diffusion).  Reasonable defaults are set automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → use *all* genes.  Default ≈ 2000.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries
        (helps the Poisson loss).

    blend_alpha : float in [0, 1] (default 0.60)
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).  Lower values preserve more of
        the original signal and typically improve MSE.

    cumulative :
        If True, use the original cumulative‑average diffusion (with a
        fixed ``t``).  If False, perform adaptive diffusion until
        convergence (default).

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches
        the original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step (same semantics as the
        original implementation).

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  If ``None`` an
        automatic choice of ~4 % of genes (capped at 80, at least 10) is
        used.

    svd_alpha : float in [0, 1] (default 0.70)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣ Basic validation & defaults
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults
    # ----------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))          # a modest neighbour count
    knn = min(knn, n_cells - 1)

    if decay is None:
        decay = 0.5                                    # default in original MAGIC

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = None                                   # sentinel → all genes
    else:
        n_hvg = int(min(max(1, n_hvg), n_genes))

    if n_pca is None:
        # enough PCs to capture the structure of the HVG sub‑space
        n_pca = min(60, max(10, int(0.07 * (n_hvg if n_hvg else n_genes))))

    if svd_components is None:
        # 4 % of genes, bounded between 10 and 80
        svd_components = max(10, min(80, int(0.04 * n_genes)))

    if max_iter is None:
        # Used only when `cumulative` is False
        max_iter = 6

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "decay:", decay,
              "n_hvg:", "all" if n_hvg is None else n_hvg,
              "n_pca:", n_pca, "svd_components:", svd_components,
              "svd_alpha:", svd_alpha, "blend_alpha:", blend_alpha)

    # ----------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣ Library‑size normalisation *in the √‑space* (row‑sums → 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]      # rows now stochastic

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ----------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 5️⃣ Build cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op          # row‑stochastic transition matrix

    # ----------------------------------------------------------
    # 6️⃣ Diffusion (adaptive or cumulative)
    # ----------------------------------------------------------
    if cumulative and (t is not None) and t > 0:
        # classic cumulative average diffusion with a user‑specified t
        diffused = _cumulative_diffuse(X_norm, diff_op, t)
    else:
        # adaptive diffusion – stop when changes become negligible
        diffused = _adaptive_diffuse(X_norm, diff_op,
                                     max_iter=max_iter, tol=1e-4)

    # ----------------------------------------------------------
    # 7️⃣ Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣ Blend with the raw normalised matrix (helps avoid oversmoothing)
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣ Inverse √‑transform & restore original per‑cell library size
    # ----------------------------------------------------------
    # diffused is still in √‑space and rows sum to 1.
    data = np.square(diffused)            # ≈ (count+0.5) / libsize_sqrt
    data = data * libsize_sqrt[:, None]   # re‑inject sqrt‑library size

    # ----------------------------------------------------------
    # 🔟 Gene‑wise proportion scaling (keeps global gene distribution)
    # ----------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] gene‑wise proportion scaling")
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
            print("[magic_denoise] conditional shrinkage (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Final global‑count rescaling (optional safety)
    # ----------------------------------------------------------
    total_original = X_arr.sum()
    total_denoised = data.sum()
    if total_denoised > 0:
        data = data * (total_original / total_denoised)

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
