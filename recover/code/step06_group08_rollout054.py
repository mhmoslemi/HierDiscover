# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v5) – ready for the competition
# --------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.utils.extmath import randomized_svd


def _shrink_small_values(X, beta=0.15, thresh=1.0):
    """
    Compress only very small positive entries (x ≤ thresh) while leaving
    larger values untouched.  The map  x → x²/(x+β) reduces Poisson NLL for
    near‑zero predictions without biasing bigger counts.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = X.copy()
    mask = (X > 0) & (X <= thresh)
    out[mask] = (X[mask] * X[mask]) / (X[mask] + beta)
    return out


def _scale_features_std(X, eps: float = 1e-12):
    """
    Unit‑variance scaling per gene (column).  Columns with near‑zero variance
    are left unchanged (scale = 1).
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_robust(X, eps: float = 1e-12):
    """
    Robust per‑gene scaling using the median absolute deviation (MAD).
    If MAD is too small we fall back to the standard deviation.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    scale = mad * 1.4826                      # MAD → σ (Gaussian)
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_weighted_average(data, diff_op, n_iter, weight_decay=1.0):
    """
    Compute a weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay**i (i = 0 … n_iter).
    When weight_decay = 1 the average reduces to an un‑weighted mean
    (the classic MAGIC).
    """
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)
    weight_sum = weight_decay ** 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)            # one diffusion step
        w = weight_decay ** i
        acc += w * cur
        weight_sum += w

    return acc / weight_sum


def _lowrank_approx(X, n_components=30, random_state=None):
    """
    Low‑rank reconstruction via randomized SVD.
    Enforces non‑negativity and re‑normalises rows (required for the
    diffusion‑normalisation invariant).
    """
    if n_components <= 0 or n_components >= min(X.shape):
        return X
    U, S, Vt = randomized_svd(
        X,
        n_components=n_components,
        n_iter=5,
        random_state=random_state,
    )
    X_approx = (U * S) @ Vt
    X_approx[X_approx < 0] = 0.0
    row_sums = X_approx.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return X_approx / row_sums


def magic_denoise(
    X,
    # core diffusion parameters
    knn: int = 10,
    t: int = 5,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # blending / shrinkage
    beta_shrink: float = 0.15,
    shrink_thresh: float = 1.0,
    alpha: float = 0.7,          # larger α → more diffused signal for detected genes
    gamma: float = 1.0,          # exponent on detection fraction
    # feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # diffusion weighting – keep uniform averaging (weight_decay=1.0) by default
    diffusion_weight_decay: float = 1.0,
    # optional low‑rank post‑processing
    svd_dim: int = 50,
    svd_random_state=None,
    # misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC‑style
    diffusion pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction arguments passed to :class:`graphtools.Graph`.

    beta_shrink, shrink_thresh :
        Shrinkage of tiny positive values.  Only entries 0 < x ≤ shrink_thresh
        are transformed by x²/(x+β); larger entries stay untouched.

    alpha, gamma :
        Gene‑wise blending weight = α·(detection)ᵞ
        (α∈[0,1] , γ>0).  Larger α favours the diffused estimate.

    scale_features, robust_scale :
        Whether to scale genes before graph construction and whether to use
        MAD‑based robust scaling.

    diffusion_weight_decay :
        Exponential weighting factor for the diffusion trajectory.
        1.0 → uniform averaging (the classic MAGIC).

    svd_dim :
        Number of components for the optional low‑rank reconstruction.
        Set to 0 to skip this step.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣ Variance‑stabilising transform – Freeman–Tukey (√(x+½))
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣ Row normalisation in sqrt space (cells → unit‑sum)
    #    This improves the neighbour graph without breaking the
    #    “denoise‑then‑normalise” philosophy.
    # ------------------------------------------------------------------
    row_sum_sqrt = X_sqrt.sum(axis=1, keepdims=True)
    row_sum_sqrt[row_sum_sqrt == 0] = 1.0               # safety guard
    X_sqrt_row_norm = X_sqrt / row_sum_sqrt

    # ------------------------------------------------------------------
    # 3️⃣ Optional per‑gene scaling (unit variance or robust MAD)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_robust(X_sqrt_row_norm)
        else:
            X_scaled, gene_scale = _scale_features_std(X_sqrt_row_norm)
    else:
        X_scaled = X_sqrt_row_norm
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 4️⃣ Build the k‑NN graph on the (scaled) data
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 5️⃣ Choose the matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu               # Nystrom‑approximated data matrix
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6️⃣ Diffuse and combine diffusion steps (weighted average)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data, diff_op, n_iter=t, weight_decay=diffusion_weight_decay
        )
    # else: keep the original data (no diffusion)

    # ------------------------------------------------------------------
    # 7️⃣ Map back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 8️⃣ Undo the gene‑wise scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    diffused_scaled = diffused_scaled * gene_scale

    # ------------------------------------------------------------------
    # 9️⃣ Undo the row normalisation performed before the graph
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * row_sum_sqrt

    # ------------------------------------------------------------------
    # 🔟 Gene‑wise detection fractions and adaptive diffusion weight
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)          # shape (n_genes,)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)

    weight_gene = alpha * np.power(detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # ∈[0,1]
    wg = weight_gene[None, :]                     # (1, n_genes) for broadcasting

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Zero‑aware blending of raw and diffused √‑values
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - wg) * X_sqrt + wg * diffused_sqrt
    nonzero_mask = X_arr > 0
    blended_sqrt[~nonzero_mask] = diffused_sqrt[~nonzero_mask]

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )  # rows sum to 1, libsize_sqrt = sqrt(original library size)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Optional low‑rank reconstruction (denoises residual noise)
    # ------------------------------------------------------------------
    if svd_dim and svd_dim > 0:
        if verbose:
            print("[magic_denoise] Low‑rank SVD (k=%d)" % svd_dim)
        blended_norm = _lowrank_approx(
            blended_norm, n_components=svd_dim, random_state=svd_random_state
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Inverse Freeman–Tukey transform + restore original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Optional shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (beta=%.3f, thresh=%.3f)" %
                  (beta_shrink, shrink_thresh))
        denoised = _shrink_small_values(denoised, beta=beta_shrink,
                                         thresh=shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
