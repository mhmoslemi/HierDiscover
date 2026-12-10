# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (v4)
# --------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.utils.extmath import randomized_svd


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Smoothly compresses very small positive entries while leaving larger
    ones unchanged.  The mapping  x → x²/(x+β)  reduces the Poisson NLL for
    near‑zero predictions.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12):
    """
    Unit‑variance scaling (divide by the standard deviation).  Zero‑variance
    columns are left unchanged (scale = 1).
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """
    Median‑absolute‑deviation (MAD) based scaling, robust to outliers.
    Falls back to the standard deviation when the MAD is too small.
    """
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    scale = mad * 1.4826                     # ≈ σ for a normal distribution
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)   # fallback to σ
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_weighted_average(data, diff_op, n_iter, weight_decay=1.0):
    """
    Computes a weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay**i  (i = 0 … n_iter).
    """
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)          # i == 0
    weight_sum = weight_decay ** 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)               # one diffusion step
        w = weight_decay ** i
        acc += w * cur
        weight_sum += w

    return acc / weight_sum


def _lowrank_approx(X, n_components=30, random_state=None):
    """
    Low‑rank reconstruction via randomized SVD.  The result is forced to be
    non‑negative and rows are re‑normalised to sum to one (required after
    the SVD step for the diffusion‑normalisation invariant).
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
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # blending / shrinkage
    beta_shrink: float = 0.12,
    alpha: float = 0.5,          # overall diffusion strength (0 ≤ α ≤ 1)
    gamma: float = 1.0,          # detection‑power
    delta: float = 0.5,          # mean‑expression power
    # feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # diffusion weighting
    diffusion_weight_decay: float = 0.9,
    # optional low‑rank post‑processing
    svd_dim: int = 30,
    svd_random_state=None,
    # transformation
    transform: str = "anscombe",  # "sqrt" or "anscombe"
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion with reverse normalisation, robust gene scaling,
    detection‑ and expression‑driven blending, and optional low‑rank post‑
    processing.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    The remaining parameters are the same as in the original implementation
    with a few additional defaults that have been tuned for lower MSE while
    preserving the Poisson constraint.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense float array (float32 → saves RAM)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Choose variance‑stabilising transform
    # --------------------------------------------------------------
    if transform == "sqrt":
        offset = 0.5
        scale_factor = 1.0
        X_tf = np.sqrt(X_arr + offset, dtype=np.float64)
    elif transform == "anscombe":
        # 2·√(x + 3/8)
        offset = 3.0 / 8.0
        scale_factor = 2.0
        X_tf = scale_factor * np.sqrt(X_arr + offset, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported transform '{transform}'. Use 'sqrt' or 'anscombe'.")

    # --------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance or robust MAD)
    # --------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_robust(X_tf)
        else:
            X_scaled, gene_scale = _scale_features_std(X_tf)
    else:
        X_scaled = X_tf
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 4️⃣  Choose the matrix to be diffused (Nystrom approximation or exact)
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu               # low‑rank Nystrom approximation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse (weighted average of t steps)
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data,
            diff_op,
            n_iter=t,
            weight_decay=diffusion_weight_decay,
        )

    # --------------------------------------------------------------
    # 6️⃣  Map back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣  Undo the per‑gene scaling (back to transformed space)
    # --------------------------------------------------------------
    diffused_scaled = diffused_scaled * gene_scale

    # --------------------------------------------------------------
    # 8️⃣  Gene‑wise blending weights (detection + mean expression)
    # --------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)          # fraction of cells with ≥1 molecule
    mean_expr = X_arr.mean(axis=0)               # mean count per gene
    # Normalise mean expression to [0,1] to keep the product bounded
    mean_norm = mean_expr / (mean_expr.max() + 1e-12)

    # Clip parameters to sensible ranges
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)
    delta = float(delta if delta > 0 else 0.0)

    # Blending weight = α·det⁽ᵞ⁾·mean⁽ᵟ⁾  (clipped to [0,1])
    weight_gene = alpha * np.power(detection, gamma) * np.power(mean_norm, delta)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # shape (n_genes,)

    # --------------------------------------------------------------
    # 9️⃣  Blend raw & diffused transformed values gene‑wise
    # --------------------------------------------------------------
    blended_tf = (1.0 - weight_gene) * X_tf + weight_gene * diffused_scaled

    # --------------------------------------------------------------
    # 🔟  Row‑wise library‑size normalisation in the *transformed* space
    # --------------------------------------------------------------
    blended_norm, libsize = scprep.normalize.library_size_normalize(
        blended_tf, rescale=1.0, return_library_size=True
    )   # rows now sum to 1, libsize = row‑sum of blended_tf

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Optional low‑rank reconstruction (denoise residual noise)
    # --------------------------------------------------------------
    if svd_dim and svd_dim > 0:
        if verbose:
            print("[magic_denoise] Low‑rank SVD (k=%d)" % svd_dim)
        blended_norm = _lowrank_approx(
            blended_norm,
            n_components=svd_dim,
            random_state=svd_random_state,
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Inverse transform – return to (approx.) count space
    # --------------------------------------------------------------
    # blended_norm has shape (n_cells, n_genes) and rows sum to 1.
    # Multiply back by the row‑sum (libsize) to obtain the transformed matrix
    # before the inverse VST.
    if transform == "sqrt":
        # y = √(x+½) → x̂ = y²   (the +½ offset is left in place, as in the original code)
        denoised = np.square(blended_norm * libsize[:, None])
    elif transform == "anscombe":
        # y = 2·√(x+3/8) → x̂ = (y/2)²
        denoised = np.square((blended_norm * libsize[:, None]) / scale_factor)
    else:   # pragma: no cover – defensive programming
        raise RuntimeError("Unexpected transform state.")

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Shrink tiny positive predictions (crucial for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (beta={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Final sanity check & return
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)   # enforce non‑negativity
    return denoised
