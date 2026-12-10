# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v4)
# --------------------------------------------------------------
#   – robust per‑gene scaling (MAD) by default
#   – larger k‑NN, exponential diffusion weighting
#   – slightly stronger low‑rank post‑processing
#   – gentler shrinkage of near‑zero values
#   – all hyper‑parameters configurable
# --------------------------------------------------------------

import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.utils.extmath import randomized_svd


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving larger ones unchanged.
    The smooth compression  x → x²/(x+β)  reduces the Poisson NLL for near‑zero predictions.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12):
    """Standard‑scale each gene (column) to unit variance."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """Robust per‑gene scaling using the MAD (median absolute deviation)."""
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    # MAD → σ estimate for a normal distribution
    scale = mad * 1.4826
    # fallback to standard deviation where MAD is tiny
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_weighted_average(data, diff_op, n_iter, weight_decay=1.0):
    """Weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay**i  (i = 0 … n_iter)."""
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)   # step 0 weight
    weight_sum = weight_decay ** 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)               # one diffusion step
        w = weight_decay ** i                # weight for this step
        acc += w * cur
        weight_sum += w

    return acc / weight_sum


def _lowrank_approx(X, n_components=30, random_state=None):
    """Low‑rank reconstruction via randomized SVD.
    Non‑negative entries are forced to zero and rows are re‑normalised."""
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
    # ------------------------ graph / diffusion ------------------------
    knn: int = 30,                # more neighbours than the original default
    t: int = 4,                   # diffusion steps (same as v3)
    n_pca: int = 50,
    solver: str = "approximate",  # keep original Nystrom approximation
    decay: float = 0.5,          # standard kernel decay
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # ------------------------ shrink / blending ------------------------
    beta_shrink: float = 0.10,    # a bit gentler than v3 (0.15)
    alpha: float = 0.6,           # a little more diffusion weight
    gamma: float = 1.0,
    # ------------------------ feature scaling ------------------------
    scale_features: bool = True,
    robust_scale: bool = True,    # MAD scaling by default (was False)
    # ------------------------ diffusion weighting --------------------
    diffusion_weight_decay: float = 1.1,  # favour later diffusion steps
    # ------------------------ low‑rank post‑processing ----------------
    svd_dim: int = 60,               # stronger SVD denoising
    svd_random_state=None,
    # ------------------------ misc ------------------------
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion with reverse normalisation, robust gene scaling and
    a lightweight low‑rank post‑processing step.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph
        Parameters passed to :class:`graphtools.Graph`.

    beta_shrink : float, default 0.10
        Strength of the post‑processing shrinkage (x²/(x+β)).  Set to 0 to
        disable.

    alpha, gamma : float, default 0.6 / 1.0
        Gene‑wise diffusion weight = α·(detection)ᵞ.  α∈[0,1].

    scale_features : bool, default True
        Whether to scale genes before graph construction.

    robust_scale : bool, default True
        Use MAD‑based robust scaling instead of standard‑deviation scaling.

    diffusion_weight_decay : float, default 1.1
        Exponential weighting of diffusion steps.  >1 gives more weight to
        later (more diffused) steps.

    svd_dim : int, default 60
        Number of components for the optional low‑rank reconstruction
        (set to 0 to skip this step).

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform – Freeman–Tukey (sqrt(x+½))
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance or robust MAD)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_robust(X_sqrt)
        else:
            X_scaled, gene_scale = _scale_features_std(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on the (scaled) data
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 4   # a bit larger than before (3→4×)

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
    diff_op = graph.diff_op          # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose the matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nystrom‑approximated low‑dim data matrix (fast)
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse – weighted average of t diffusion steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data,
            diff_op,
            n_iter=t,
            weight_decay=diffusion_weight_decay,
        )
    # else: keep the original matrix (no diffusion)

    # ------------------------------------------------------------------
    # 6️⃣  Map back to gene space (inverse Nystrom if needed) and to array
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo the per‑gene scaling (return to sqrt‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale   # broadcasting

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise detection fractions and adaptive blending weight
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)          # fraction of cells where gene is non‑zero
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)

    weight_gene = alpha * np.power(detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # ∈[0,1]

    # ------------------------------------------------------------------
    # 9️⃣  Blend raw and diffused sqrt‑values gene‑wise
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 🔟  Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )   # rows now sum to 1, libsize_sqrt = sqrt(original library size)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Optional low‑rank reconstruction (denoises residual noise)
    # ------------------------------------------------------------------
    if svd_dim and svd_dim > 0:
        if verbose:
            print("[magic_denoise] Low‑rank SVD (k=%d)" % svd_dim)
        blended_norm = _lowrank_approx(
            blended_norm,
            n_components=svd_dim,
            random_state=svd_random_state,
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Inverse Freeman–Tukey transform + restore original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Optional shrinkage of tiny positive values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (beta={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
