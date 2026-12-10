# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v4)
# --------------------------------------------------------------
import time
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.utils.extmath import randomized_svd


def _anscombe_transform(X: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Variance‑stabilising transform for Poisson data (Anscombe).
    Returns sqrt(x + offset).
    """
    return np.sqrt(X + offset)


def _inverse_anscombe(Y: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Inverse of the Anscombe transform: (y**2 - offset), clipped to >=0.
    """
    out = Y * Y - offset
    np.maximum(out, 0.0, out=out)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12):
    """Standard scaling (zero‑mean, unit‑variance)."""
    mu = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    scale = np.where(std > eps, std, 1.0)
    X_scaled = (X - mu) / scale
    return X_scaled, (mu, scale)


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """MAD‑based robust scaling (zero‑median, unit‑MAD)."""
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    # Convert MAD to an estimator of σ for a normal distribution
    scale = mad * 1.4826
    # Fall back to std where MAD is too small
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)
    scale[scale < eps] = 1.0
    X_scaled = (X - median) / scale
    return X_scaled, (median, scale)


def _diffuse_weighted_average(data, diff_op, n_iter, weight_decay=1.0):
    """
    Weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay**i   (i = 0 … n_iter).
    """
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)
    weight_sum = weight_decay ** 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        w = weight_decay ** i
        acc += w * cur
        weight_sum += w

    return acc / weight_sum


def _lowrank_approx(X, n_components=30, random_state=None):
    """
    Low‑rank reconstruction using randomized SVD.
    The result is forced to be non‑negative and rows are renormalised
    to sum to one (required because diffusion preserves a row‑stochastic
    structure).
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


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Smooth compression for near‑zero predictions:
        f(x) = x**2 / (x + β)
    Reduces Poisson NLL for tiny positive entries.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def magic_denoise(
    X,
    # Core diffusion parameters
    knn: int = 15,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.9,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # Blending / weighting
    alpha: float = 0.6,          # max diffusion weight per gene
    gamma: float = 1.0,          # detection exponent
    delta: float = 1.0,          # mean‑expression exponent (extra term)
    # Feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # Diffusion weighting (exponential decay of later steps)
    diffusion_weight_decay: float = 0.8,
    # Low‑rank post‑processing (set to 0 to disable)
    svd_dim: int = 0,
    svd_random_state=None,
    # Shrinkage of tiny values
    beta_shrink: float = 0.08,
    # Misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion with reverse normalisation, robust per‑gene scaling,
    adaptive gene‑wise blending and optional low‑rank reconstruction.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Parameters passed to ``graphtools.Graph``.

    alpha, gamma, delta :
        Gene‑wise diffusion weight = α·(detection)ᵞ·(mean/mean_max)ᵟ.
        α∈[0,1] caps the maximal contribution of diffusion.
        γ controls how strongly detection frequency influences the weight.
        δ adds a mean‑expression modulation (default 1 = linear).

    scale_features, robust_scale :
        Switches for per‑gene scaling before graph construction.
        Robust scaling (MAD) is the default because it is less affected
        by outliers.

    diffusion_weight_decay :
        Exponential factor for weighting the diffusion trajectory.
        Values <1 put more emphasis on early (less diffused) steps,
        reducing oversmoothing.

    svd_dim :
        Number of components for optional low‑rank reconstruction
        (0 → skip this step).  Low‑rank reconstruction can be useful
        for very noisy data but may hurt subtle biological variation,
        therefore the default is to skip it.

    beta_shrink :
        Strength of the tiny‑value shrinkage f(x)=x²/(x+β).
        Small β pushes near‑zero predictions to exact zero,
        improving Poisson NLL.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (fractional) counts – still on the original count
        scale (no library‑size normalisation applied after the
        function returns).
    """
    start_time = time.time()

    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform – Anscombe (sqrt(x + 3/8))
    # ------------------------------------------------------------------
    vt_offset = 3.0 / 8.0
    X_vt = _anscombe_transform(X_arr, offset=vt_offset)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (robust MAD or standard deviation)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, (cent, scale) = _scale_features_robust(X_vt)
        else:
            X_scaled, (cent, scale) = _scale_features_std(X_vt)
    else:
        X_scaled = X_vt
        cent = np.zeros(n_genes, dtype=np.float64)
        scale = np.ones(n_genes, dtype=np.float64)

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
    # 4️⃣  Choose matrix that will be diffused (Nystrom approximation if requested)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu               # Nystrom‑approximated data matrix
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse and combine diffusion steps (exponential weighting)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data, diff_op, n_iter=t, weight_decay=diffusion_weight_decay
        )
    # else: keep the original (no diffusion)

    # ------------------------------------------------------------------
    # 6️⃣  Map back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo the gene‑wise scaling (back to the variance‑stabilised space)
    # ------------------------------------------------------------------
    # NOTE: we only need to reverse the *centering* and *scaling* that were
    # applied before the graph construction.
    diffused_vt = diffused_scaled * scale + cent

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise blending weight (detection & mean expression)
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)                # detection fraction per gene
    mean_expr = X_arr.mean(axis=0)                     # raw mean per gene
    # Normalise mean expression to [0,1] to keep the weight bounded
    mean_norm = mean_expr / (mean_expr.max() + 1e-12)

    # Blend factor per gene (capped at 1)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = max(float(gamma), 0.0)
    delta = max(float(delta), 0.0)

    weight_gene = alpha * np.power(detection, gamma) * np.power(mean_norm, delta)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # shape (n_genes,)

    # ------------------------------------------------------------------
    # 9️⃣  Blend raw and diffused variance‑stabilised values gene‑wise
    # ------------------------------------------------------------------
    blended_vt = (1.0 - weight_gene) * X_vt + weight_gene * diffused_vt

    # ------------------------------------------------------------------
    # 🔟  Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # ------------------------------------------------------------------
    # After blending we normalise rows in the *variance‑stabilised* space.
    # This is the “reverse‑normalisation” trick that gives good Poisson scores.
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_vt, rescale=1.0, return_library_size=True
    )  # rows sum to 1, libsize_sqrt = sqrt(original library size)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Optional low‑rank reconstruction (helps very noisy data)
    # ------------------------------------------------------------------
    if svd_dim and svd_dim > 0:
        if verbose:
            print("[magic_denoise] Low‑rank SVD (k=%d)" % svd_dim)
        blended_norm = _lowrank_approx(
            blended_norm, n_components=svd_dim, random_state=svd_random_state
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Inverse Anscombe transform + restore original library size
    # ------------------------------------------------------------------
    # Inverse VST:  (y**2 - offset) → approximate raw counts (still scaled by
    # the library‑size factor).  Clip to zero to avoid negative values.
    denoised = _inverse_anscombe(blended_norm, offset=vt_offset) * libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Optional shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (beta={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Final safety – non‑negative & same shape as input
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        elapsed = time.time() - start_time
        print("[magic_denoise] Finished in {:.2f} s".format(elapsed))

    return denoised
