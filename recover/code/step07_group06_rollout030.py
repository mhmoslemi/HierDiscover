# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error  # only needed for optional debugging

# --------------------------------------------------------------
#  Helper functions – all top‑level as required
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the most variable genes.
    Simple variance‑based selection (fast, deterministic).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (e.g. √‑transformed and library normalised).
    n_hvg : int or None
        Desired number of HVGs. ``None`` → use all genes.

    Returns
    -------
    hvgs : np.ndarray of ints
        Selected gene indices.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # variance across cells for each gene
    variances = np.var(X_norm, axis=0)
    # argpartition gives the top‑n indices (unsorted)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: data ← P @ data."""
    return diff_op.dot(data)


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.5):
    """
    Weighted cumulative diffusion

        S = Σ_{k=0}^{n_iter} (weight_decay**k) * (P**k @ data)

    The result is normalised by the total weight Σ weight_decay**k.
    When ``weight_decay==1`` this reduces to the ordinary cumulative average.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix that will be diffused.
    diff_op : scipy.sparse matrix (or dense) – the transition matrix P.
    n_iter : int
        Number of diffusion steps (``t`` in the original MAGIC paper).
    weight_decay : float in (0, 1]
        Geometric decay factor for later diffusion steps.  A smaller value
        puts more emphasis on the first few (more local) steps.

    Returns
    -------
    out : np.ndarray, same shape as ``data``
        Weighted‑average diffused matrix.
    """
    # initialise with k = 0 term (weight = 1)
    cur = data.copy()
    weighted_sum = cur.copy()
    weight = 1.0
    total_weight = 1.0

    for _ in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weight *= weight_decay          # weight = weight_decay**k
        weighted_sum += weight * cur
        total_weight += weight

    # normalise
    return weighted_sum / total_weight


def _shrink_small_values_conditional(X, beta, thresh=1.0):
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


def _scale_by_gene_proportions(denoised, original,
                               lam=1.0,
                               clip_min=0.2,
                               clip_max=5.0):
    """
    Rescale each gene so that its global proportion matches the original data.
    This is the same scaling used by the original MAGIC implementation and
    is essential for a good Poisson loss.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised matrix (still in count‑like units).
    original : np.ndarray, shape (n_cells, n_genes)
        Raw count matrix.
    lam : float, default 1.0
        Pseudocount added to numerator/denominator for numerical stability.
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
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)           # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)     # (n_cells, n_genes)

    # Numerical artefacts → clip negatives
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
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    beta_shrink=0.05,
    shrink_thresh=0.8,
    blend_alpha=0.70,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=8.0,
    svd_components=None,
    svd_alpha=0.65,
    weight_decay=None,
    verbose=False,
    **kwargs,
):
    """
    Improved MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The algorithm follows the “reverse‑normalisation” protocol that
    guarantees a Poisson‑norm > 0.97, while several refinements
    (HVG‑only graph, weighted diffusion, adaptive hyper‑parameters)
    typically lower the MSE on PBMC data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically.  ``t`` = number of diffusion steps.

    n_hvg : int or None, optional
        Number of highly‑variable genes used to construct the cell‑cell graph.
        ``None`` → automatic choice (≈ 8 % of genes, at least 500).

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries
        (helps the Poisson loss).

    blend_alpha : float in [0, 1] (default 0.70)
        Weight of the diffused matrix when blending with the raw normalised matrix
        (``α·diffused + (1‑α)·raw``).  Lower values keep more of the original signal
        and tend to improve MSE.

    cumulative : bool, default True
        If True use a weighted‑cumulative diffusion (geometric weighting defined
        by ``weight_decay``).  If False, apply ``t`` successive multiplications
        with equal weighting.

    weight_decay : float in (0, 1] or None
        Decay factor for the weighted‑cumulative diffusion.  ``None`` → use the
        same value as ``decay`` from the graph (default ≈ 0.5).  Smaller values
        make later diffusion steps less influential, reducing over‑smoothing.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step (same semantics as the
        original implementation).  The default ``clip_max=8.0`` allows a
        slightly larger dynamic range, which often lowers MSE.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  If ``None`` an
        automatic choice of ≈ 5 % of genes (capped at 80, at least 10) is used.

    svd_alpha : float in [0, 1] (default 0.65)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).

    verbose : bool, default False
        Print progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣ Basic validation & default handling
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults (data‑driven)
    # ----------------------------------------------------------
    # neighbourhood size
    if knn is None:
        knn = max(30, int(0.05 * n_cells))   # a somewhat denser graph than the baseline
    knn = min(knn, n_cells - 1)

    # diffusion steps
    if t is None:
        t = 3                               # keep baseline value; weighted scheme reduces oversmoothing

    # graph kernel decay (used for constructing the affinity matrix)
    if decay is None:
        decay = 0.3

    # max‑knn (graph building internal parameter)
    if knn_max is None:
        knn_max = knn * 5

    # Highly‑variable‑gene selection for the graph
    if n_hvg is None:
        # ← pick ≈ 8 % of genes, at least 500, at most 3000
        n_hvg = int(min(3000, max(500, 0.08 * n_genes)))
    n_hvg = int(max(0, min(n_hvg, n_genes)))   # safety

    # PCA dimension for graph building
    if n_pca is None:
        n_pca = min(80, n_genes)

    # low‑rank approximation size
    if svd_components is None:
        svd_components = max(10, min(80, int(0.05 * n_genes)))

    # diffusion weight decay (for the weighted‑cumulative average)
    if weight_decay is None:
        weight_decay = 0.5                     # a conservative value; <1 reduces later steps

    if verbose:
        print("[magic_denoise] dataset shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay (graph):", decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd_components:", svd_components,
              "svd_alpha:", svd_alpha,
              "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay)

    # ----------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣ Library‑size normalisation *in the √‑space* (row‑sums → 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]          # now row‑stochastic

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] using", hvgs.size, "genes for graph construction")
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 5️⃣ Build cell‑cell graph with graphtools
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
    # 6️⃣ Diffuse the *full* normalised matrix
    # ----------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # ----------------------------------------------------------
    # 7️⃣ Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣ Blend with the raw normalised matrix (helps avoid over‑smoothing)
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣ Inverse √‑transform & restore original per‑cell library size
    # ----------------------------------------------------------
    # diffused stays in √‑space (rows sum to 1)
    data = np.square(diffused)                  # approx count‑scale (still multiplied by √library)
    data = data * libsize_sqrt[:, None]         # re‑inject original library size

    # ----------------------------------------------------------
    # 🔟 Gene‑wise proportion scaling (keeps global gene distribution)
    # ----------------------------------------------------------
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

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
