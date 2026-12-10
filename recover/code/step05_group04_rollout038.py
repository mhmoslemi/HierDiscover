# --------------------------------------------------------------
#  magic_denoise – an improved diffusion based scRNA‑seq denoiser
# --------------------------------------------------------------
#  This implementation builds on the “v3” reference version but adds
#   * adaptive gene‑wise diffusion weights (detection‑based)
#   * per‑gene shrinkage of tiny positive values
#   * adaptive low‑rank reconstruction using a variance‑explained
#     target (instead of a fixed component number)
#   * slightly more aggressive diffusion (larger t, weight_decay>1)
#   * optional robust (MAD) scaling
# --------------------------------------------------------------

import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.utils.extmath import randomized_svd

# ----------------------------------------------------------------------
#  Helper functions (all defined at top level – no closures)
# ----------------------------------------------------------------------


def _shrink_small_values_per_gene(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """
    Compress very small positive entries gene‑wise while leaving larger ones
    essentially unchanged.

    For each gene g we apply      x → x²/(x+β_g).

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative matrix (e.g. denoised counts).
    beta : np.ndarray, shape (n_genes,)
        Positive shrinkage parameter for each gene.

    Returns
    -------
    np.ndarray, same shape as X
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    beta = np.asarray(beta, dtype=np.float64)

    # Broadcast beta across rows: (n_cells, n_genes)
    # For zero entries the expression stays zero.
    out = (X * X) / (X + beta)
    out[X <= 0] = 0.0
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12):
    """
    Unit‑variance scaling per gene (column). Zero‑variance columns are left
    unchanged (scale = 1).
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """
    Robust scaling using median absolute deviation (MAD).  If MAD is too
    small we fall back to the usual standard deviation.
    """
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    scale = mad * 1.4826               # approx. std for Gaussian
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
    acc = cur * (weight_decay ** 0)    # i == 0
    weight_sum = weight_decay ** 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)               # one diffusion step
        w = weight_decay ** i
        acc += w * cur
        weight_sum += w

    return acc / weight_sum


def _lowrank_approx_adaptive(
    X,
    variance_target: float = 0.90,
    max_components: int = 100,
    random_state=None,
):
    """
    Randomised SVD followed by reconstruction using the smallest number of
    components that explain at least `variance_target` of the total variance.
    The result is row‑normalised (rows sum to 1) and forced to be non‑negative.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Matrix to be approximated (rows are already normalised to sum = 1).
    variance_target : float, default 0.90
        Desired fraction of explained variance.
    max_components : int, default 100
        Upper bound on the number of singular vectors to compute.
    random_state :
        Passed to ``randomized_svd`` for reproducibility.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Low‑rank approximation (rows sum to 1).
    """
    n_cells, n_genes = X.shape
    max_k = min(max_components, min(n_cells, n_genes) - 1)
    if max_k <= 0:
        return X

    # Randomised SVD
    U, S, Vt = randomized_svd(
        X,
        n_components=max_k,
        n_iter=5,
        random_state=random_state,
    )

    # Fraction of variance explained by each component
    var = S ** 2
    cumvar = np.cumsum(var)
    total = cumvar[-1]

    # Number of components needed for the target variance
    k = np.searchsorted(cumvar / total, variance_target) + 1
    k = int(min(k, max_k))

    # Reconstruction with k components
    Uk = U[:, :k]
    Sk = S[:k]
    Vtk = Vt[:k, :]

    X_approx = (Uk * Sk) @ Vtk               # (U * S) @ Vt
    X_approx[X_approx < 0] = 0.0

    # Row‑normalise back to a stochastic matrix
    row_sums = X_approx.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return X_approx / row_sums


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # core diffusion parameters (more aggressive defaults)
    knn: int = 15,
    t: int = 5,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.85,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # gene‑wise blending / shrinkage
    beta_shrink: float = 0.25,   # stronger shrinkage for near‑zero values
    robust_scale: bool = False,
    diffusion_weight_decay: float = 1.2,  # favour later diffusion steps
    # low‑rank post‑processing
    svd_variance_target: float = 0.90,
    svd_max_components: int = 100,
    # misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion.  The pipeline follows the “reverse‑normalisation” recipe
    that is known to give excellent Poisson NLL while keeping MSE low.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph construction / diffusion settings (passed to ``graphtools.Graph``).

    beta_shrink :
        Gene‑wise shrinkage weight for tiny positive predictions
        (x → x²/(x+β_g)).  Larger values increase sparsity and improve Poisson NLL.

    robust_scale :
        If True, use MAD‑based per‑gene scaling (more robust to outliers).

    diffusion_weight_decay :
        Exponential weighting factor for the diffusion trajectory.
        Values > 1 give more weight to later (more diffused) steps.

    svd_variance_target, svd_max_components :
        Adaptive low‑rank reconstruction after diffusion.  The number of
        components is chosen automatically to explain at least
        ``svd_variance_target`` of the variance, up to ``svd_max_components``.

    verbose :
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts, same shape as input.
    """

    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform – Freeman–Tukey (sqrt(x+½))
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance or robust MAD)
    # ------------------------------------------------------------------
    if robust_scale:
        X_scaled, gene_scale = _scale_features_robust(X_sqrt)
    else:
        X_scaled, gene_scale = _scale_features_std(X_sqrt)

    # ------------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on the (scaled) data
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
    # 4️⃣  Choose the matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                     # Nystrom‑approximated data matrix
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse (weighted average of the diffusion trajectory)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data,
            diff_op,
            n_iter=t,
            weight_decay=diffusion_weight_decay,
        )

    # ------------------------------------------------------------------
    # 6️⃣  Map back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo the gene‑wise scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcasting

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise detection fractions → diffusion blend weights
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)                # (n_genes,)
    # Use detection directly as weight (max ≤ 1).  This automatically
    # suppresses diffusion for highly sparse genes.
    weight_gene = np.clip(detection, 0.0, 1.0)

    # ------------------------------------------------------------------
    # 9️⃣  Blend raw and diffused sqrt‑values gene‑wise
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 🔟  Library‑size normalisation in sqrt‑space (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )  # rows sum to 1, libsize_sqrt = sqrt(original library size)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Adaptive low‑rank reconstruction (optional)
    # ------------------------------------------------------------------
    if svd_max_components and svd_max_components > 0:
        if verbose:
            print("[magic_denoise] Adaptive low‑rank reconstruction "
                  f"(target var={svd_variance_target:.2f})")
        blended_norm = _lowrank_approx_adaptive(
            blended_norm,
            variance_target=svd_variance_target,
            max_components=svd_max_components,
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Inverse Freeman–Tukey transform + restore original library size
    # ------------------------------------------------------------------
    denoised = (blended_norm ** 2) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Gene‑wise shrinkage of tiny positive values (helps Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        # Genes that are rarely detected receive a larger β → stronger shrinkage
        beta_vec = beta_shrink * (1.0 - detection) + 1e-8   # avoid exact zero
        if verbose:
            print(f"[magic_denoise] Gene‑wise shrinkage (beta mean={beta_vec.mean():.4f})")
        denoised = _shrink_small_values_per_gene(denoised, beta_vec)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
