# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser with gene‑wise scaling
# --------------------------------------------------------------

import numpy as np
import scprep
import scprep.utils
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD


# ----------------------------------------------------------------------
# Helper functions (top‑level)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes from a row‑normalised matrix.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.6):
    """
    Weighted average of diffusion powers:
        (w0·I + w1·P + … + w_n·Pⁿ) / Σw_i   @ data
    where w_i = weight_decay**i.
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_weight = w
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        w = weight_decay ** i
        accum += cur * w
        total_weight += w
    return accum / total_weight


def _shrink_small_values_conditional(X, beta, thresh=0.8):
    """
    For 0 < x < thresh apply x → x²/(x+β). Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    out = np.zeros_like(X, dtype=np.float64)

    # shrink very small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values untouched
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _lowrank_approximation(X, n_components, random_state=None):
    """
    Randomised truncated SVD reconstruction of a row‑stochastic matrix.
    """
    if n_components is None or n_components <= 0:
        return X

    n_cells, n_genes = X.shape
    n_components = int(min(n_components, n_cells - 1, n_genes - 1))
    if n_components <= 0:
        return X

    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        n_iter=7,                # a bit more power for accuracy
        random_state=random_state,
    )
    transformed = svd.fit_transform(X)
    X_recon = svd.inverse_transform(transformed)

    # negative values are not admissible → clip to zero
    np.maximum(X_recon, 0, out=X_recon)

    # re‑normalise rows to retain stochasticity
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _scale_genes_to_match(denoised, target,
                          min_factor=0.2, max_factor=5.0, eps=1e-12):
    """
    Scale each gene so that its mean matches the mean in the raw matrix.
    Scaling is capped to avoid exploding factors for ultra‑sparse genes.
    """
    target_means = target.mean(axis=0)
    den_means = denoised.mean(axis=0) + eps
    factor = target_means / den_means
    factor = np.clip(factor, min_factor, max_factor)
    denoised *= factor
    return denoised


# ----------------------------------------------------------------------
# Main denoising routine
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
    beta_shrink=0.03,
    shrink_thresh=0.7,
    blend_alpha=0.96,
    cumulative=True,
    weight_decay=0.7,
    lowrank_components=None,
    gene_scaling=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style
    diffusion pipeline.

    The function respects the *reverse‑normalisation* order that is required
    for the Poisson constraint, adds a lightweight gene‑wise scaling step,
    and keeps the overall runtime comfortably below the 400 s budget.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, n_hvg, lowrank_components : int / float
        Graph‑building and diffusion hyper‑parameters.  The defaults are tuned
        for the PBMC benchmark.

    beta_shrink, shrink_thresh : float
        Parameters of the conditional small‑value shrinkage (helps Poisson).

    blend_alpha : float ∈ [0,1]
        Weight of the diffused matrix when blending with the raw normalised
        matrix (`α·diffused + (1‑α)·raw`).

    cumulative, weight_decay : bool / float
        Whether to use weighted‑cumulative diffusion and the geometric decay
        factor for the weighting.

    gene_scaling : bool
        If ``True`` each gene is scaled to match its marginal mean in the raw
        data (capped to a factor of 0.2‑5).  This reduces systematic bias and
        improves the log‑normalised MSE.

    random_state, n_jobs, verbose : optional
        Reproducibility and parallelism options.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Preparations and default hyper‑parameters
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # sensible defaults (tuned on PBMC)
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 5                     # a little deeper diffusion
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(120, n_hvg)
    if lowrank_components is None:
        lowrank_components = n_pca

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay,
              "lowrank_components:", lowrank_components,
              "gene_scaling:", gene_scaling)

    # --------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe)
    # --------------------------------------------------------------
    offset = 3.0 / 8.0          # 0.375 – classic VST for Poisson data
    X_sqrt = np.sqrt(X_arr + offset)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in* √‑space  (row‑stochastic)
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 3️⃣  HVG selection (graph only)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Build cell‑cell affinity graph (graphtools)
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
    diff_op = graph.diff_op      # row‑stochastic transition matrix

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 6️⃣  Low‑rank reconstruction (regularisation)
    # --------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        diffused = _lowrank_approximation(
            diffused, lowrank_components, random_state=rnd
        )

    # --------------------------------------------------------------
    # 7️⃣  Blend with raw normalised matrix (avoid over‑smoothing)
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original library scaling
    # --------------------------------------------------------------
    # (√‑space)² → count‑scale, then multiply by the original √‑library size
    data = np.square(diffused)
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )

    # --------------------------------------------------------------
    # 9️⃣  Gene‑wise scaling to match raw marginals (helps MSE)
    # --------------------------------------------------------------
    if gene_scaling:
        data = _scale_genes_to_match(data, X_arr)

    # --------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small values (improves Poisson)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        data = _shrink_small_values_conditional(
            data, beta_shrink, shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Final safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # --------------------------------------------------------------
    # ✅  Return dense ndarray (same shape as input)
    # --------------------------------------------------------------
    return data
