# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v5)
# --------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from sklearn.utils.extmath import randomized_svd


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """
    Robust per‑gene scaling using the Median Absolute Deviation (MAD).
    Zero‑MAD genes fall back to the standard deviation.
    """
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    scale = mad * 1.4826                # MAD → σ for a normal distribution
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_weighted_average(data, diff_op, n_iter, weight_decay=1.0):
    """
    Weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay**i  (i = 0 … n_iter).
    """
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)      # i == 0
    weight_sum = weight_decay ** 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)               # one diffusion step
        w = weight_decay ** i                # weight for step i
        acc += w * cur
        weight_sum += w

    return acc / weight_sum


def _lowrank_approx(X, n_components=30, random_state=None):
    """
    Low‑rank reconstruction via randomized SVD.
    The result is forced non‑negative and rows are re‑normalised so that the
    diffusion‑normalisation invariant holds.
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


def _shrink_small_values_per_gene(X: np.ndarray, beta_vec: np.ndarray) -> np.ndarray:
    """
    Gene‑wise shrinkage of tiny positive entries.
    For each entry x > 0:  f(x) = x² / (x + β_g)  where β_g is the gene‑specific
    shrinkage strength.  This pushes near‑zero predictions toward zero,
    dramatically improving Poisson NLL for dropout‑heavy genes.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    # broadcast β_g across rows (shape (1, n_genes))
    beta = beta_vec[None, :]
    # apply only to positive entries
    shrunk = np.where(X > 0, X * X / (X + beta), 0.0)
    return shrunk


def magic_denoise(
    X,
    # core diffusion parameters – tuned for PBMC
    knn: int = 30,
    t: int = 6,
    n_pca: int = 50,
    decay: float = 0.5,
    knn_max: int = None,
    solver: str = "approximate",
    random_state=None,
    n_jobs: int = 2,
    # blending / shrinkage
    alpha: float = 0.85,               # proportion of diffused signal for detected genes
    gamma: float = 1.2,                # exponent on detection fraction
    beta_shrink: float = 0.08,         # base shrinkage strength (scaled per‑gene)
    diffusion_weight_decay: float = 0.85,
    # feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    clip_scale: float = 10.0,          # clip gene‑wise scaled values at this factor of the scale
    # low‑rank post‑processing
    svd_dim: int = 80,
    svd_random_state=None,
    # misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix with a MAGIC‑style diffusion,
    detection‑aware blending and a gene‑wise shrinkage that favours the
    Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, solver, random_state, n_jobs :
        Graph‑construction arguments passed to :class:`graphtools.Graph`.

    alpha, gamma :
        Gene‑wise diffusion weight = α·detectionᵞ (α∈[0,1], γ>0).

    beta_shrink :
        Base shrinkage strength for low‑expressed genes (the actual
        per‑gene β is β_shrink·(1 – detection)).

    diffusion_weight_decay :
        Exponential weighting factor for the diffusion trajectory.
        < 1 gives larger weight to early diffusion steps.

    scale_features, robust_scale, clip_scale :
        Feature‑wise scaling before graph construction.  If ``clip_scale`` is
        given, values larger than ``clip_scale * scale`` are clipped to that
        value, which limits the influence of extreme outliers.

    svd_dim :
        Number of SVD components for optional low‑rank reconstruction
        (set to 0 to skip).

    Returns
    -------
    denoised_X : np.ndarray (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    if n_cells == 0 or n_genes == 0:
        return np.zeros_like(X_arr)

    # ------------------------------------------------------------------
    # 1️⃣ Variance‑stabilising transform – Freeman–Tukey (√(x+½))
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣ Optional per‑gene scaling (robust MAD)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_robust(X_sqrt)
        else:
            # fallback to simple std scaling if robust is disabled
            std = np.std(X_sqrt, axis=0)
            scale = np.where(std > 1e-12, std, 1.0)
            X_scaled = X_sqrt / scale
            gene_scale = scale
        # optional clipping of extreme scaled values
        if clip_scale is not None and clip_scale > 0:
            lim = clip_scale * np.abs(gene_scale)[None, :]
            X_scaled = np.clip(X_scaled, -lim, lim)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣ Build the k‑NN graph on the (scaled) data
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
    # 4️⃣ Choose the matrix that will be diffused (approximate Nyström)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣ Diffuse and combine diffusion steps (exponential weighting)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data, diff_op, n_iter=t, weight_decay=diffusion_weight_decay
        )
    # else: keep the original data (no diffusion)

    # ------------------------------------------------------------------
    # 6️⃣ Inverse Nystrom (if applicable) → data back in gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣ Undo the gene‑wise scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale

    # ------------------------------------------------------------------
    # 8️⃣ Gene‑wise detection fractions and adaptive blending weights
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)          # (n_genes,)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)

    weight_gene = alpha * np.power(detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # ensure ∈[0,1]
    wg = weight_gene[None, :]                     # (1, n_genes)

    # ------------------------------------------------------------------
    # 9️⃣ Zero‑aware blending of raw and diffused √‑values
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - wg) * X_sqrt + wg * diffused_sqrt
    nonzero_mask = X_arr > 0
    # for cells where the original count is zero we keep the diffused estimate
    blended_sqrt[~nonzero_mask] = diffused_sqrt[~nonzero_mask]

    # ------------------------------------------------------------------
    # 🔟 Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )  # rows sum to 1, libsize_sqrt = sqrt(original library sizes)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Optional low‑rank reconstruction (denoises residual noise)
    # ------------------------------------------------------------------
    if svd_dim and svd_dim > 0:
        if verbose:
            print("[magic_denoise] Low‑rank SVD (k=%d)" % svd_dim)
        blended_norm = _lowrank_approx(
            blended_norm, n_components=svd_dim, random_state=svd_random_state
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Inverse Freeman–Tukey transform & restore original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Gene‑wise shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        # β_g = β_base * (1 - detection_g)  → stronger shrinkage for low‑detect genes
        beta_vec = beta_shrink * (1.0 - detection)
        # ensure a tiny positive floor to avoid division by zero
        beta_vec = np.where(beta_vec < 1e-8, 1e-8, beta_vec)
        denoised = _shrink_small_values_per_gene(denoised, beta_vec)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
