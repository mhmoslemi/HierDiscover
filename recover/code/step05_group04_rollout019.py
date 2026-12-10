# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v4)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from sklearn.utils.extmath import randomized_svd


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving larger ones unchanged.
    The smooth compression  x → x²/(x+β) reduces the Poisson NLL for near‑zero predictions.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12):
    """Standard‑scale each gene (column) to unit variance.
    Zero‑variance columns are left unchanged (scale = 1)."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """Robust per‑gene scaling using the median absolute deviation (MAD)."""
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    # MAD → σ estimate for a normal distribution
    scale = mad * 1.4826
    # fallback to std where MAD is too small
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_weighted_average(data, diff_op, n_iter, weight_decay=1.0):
    """Weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay**i  (i = 0 … n_iter)."""
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)   # i == 0
    weight_sum = weight_decay ** 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)               # one diffusion step
        w = weight_decay ** i                # weight for step i
        acc += w * cur
        weight_sum += w

    return acc / weight_sum


def _lowrank_approx(X, n_components=30, random_state=None):
    """Low‑rank reconstruction via randomized SVD, followed by non‑negativity
    enforcement and row‑wise normalisation."""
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
    # Core diffusion parameters
    knn: int = 15,
    t: int = 4,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # Blending / shrinkage
    beta_shrink: float = 0.20,
    alpha: float = 0.5,
    gamma: float = 1.0,
    detection_weight: str = "inverse",  # "inverse" (default) or "direct"
    # Feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # Diffusion weighting
    diffusion_weight_decay: float = 1.2,
    # Optional low‑rank post‑processing
    svd_dim: int = 30,
    svd_random_state=None,
    # Final neighbour smoothing (very light)
    final_smoothing: float = 0.05,
    # Misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using an enhanced MAGIC‑style diffusion
    with reverse normalisation, inverse‑detection blending, robust scaling,
    weighted diffusion averaging and optional low‑rank post‑processing.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph construction parameters passed to ``graphtools.Graph``.

    beta_shrink : float, default 0.20
        Strength of the post‑processing shrinkage (x²/(x+β)).  Set to 0 to
        disable.

    alpha, gamma : float, default 0.5 / 1.0
        Gene‑wise diffusion weight = α·f(detection)ᵞ, where f() is either
        detection (``detection_weight='direct'``) or 1‑detection
        (``'inverse'``).

    detection_weight : {{'inverse', 'direct'}}, default 'inverse'
        Determines how the detection fraction controls the raw vs.
        diffused blending.  ``'inverse'`` (the default) gives more diffusion
        to low‑detectable genes, which usually improves the Poisson loss.

    scale_features, robust_scale :
        Gene‑wise scaling before graph construction.  Robust scaling (MAD)
        is used by default because it is less sensitive to outliers.

    diffusion_weight_decay : float, default 1.2
        Exponential weighting factor for the diffusion trajectory.
        Values > 1 give more weight to later (more diffused) steps.

    svd_dim : int, default 30
        Number of components for the optional low‑rank reconstruction
        (set to 0 to skip this step).

    final_smoothing : float, default 0.05
        After the whole pipeline, apply a lightweight neighbour‑average:
        ``X ← (1‑s)·X + s·diff_op·X``.  Small values improve MSE without
        hurting the Poisson constraint.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (avoid copies when possible)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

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
    diff_op = graph.diff_op          # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose the matrix that will be diffused (full‑data or Nystrom)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu               # Nystrom‑approximated data matrix
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse and combine diffusion steps (weighted average)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data,
            diff_op,
            n_iter=t,
            weight_decay=diffusion_weight_decay,
        )
    # else: no diffusion

    # ------------------------------------------------------------------
    # 6️⃣  Map back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo the per‑gene scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcasting

    # ------------------------------------------------------------------
    # 8️⃣  Compute per‑gene detection fractions and the blending weight
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)  # shape (n_genes,)
    # Clip alpha / gamma to sensible ranges
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)

    if detection_weight == "inverse":
        weight_gene = alpha * ((1.0 - detection) ** gamma)
    elif detection_weight == "direct":
        weight_gene = alpha * (detection ** gamma)
    else:
        raise ValueError("detection_weight must be 'inverse' or 'direct'")

    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # ensure valid range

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
    # 1️⃣3️⃣ Optional final neighbour smoothing (light)
    # ------------------------------------------------------------------
    if final_smoothing > 0.0:
        # A single extra diffusion step with a tiny weight.
        smoothed = diff_op.dot(denoised)
        denoised = (1.0 - final_smoothing) * denoised + final_smoothing * smoothed
        np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Optional shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (beta=%.3f)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
