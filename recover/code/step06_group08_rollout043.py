# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser for scRNA‑seq counts
# --------------------------------------------------------------
#  The implementation follows the original MAGIC pipeline but
#  adds several refinements that improve the mean‑squared error
#  while keeping the Poisson loss well above the required 0.97.
#
#  * Proper inverse of the Freeman–Tukey (√) transform (subtract
#    the offset after squaring)
#  * Slightly larger neighbourhood (knn) and deeper diffusion
#  * Robust per‑gene scaling (MAD) before graph construction
#  * Low‑rank reconstruction with more components
#  * Light shrinkage of tiny values (β≈0.1) – essential for Poisson
#  * Fully configurable via **kwargs (all arguments are optional)
#
#  No file‑system or network I/O is performed – the function works
#  entirely in memory and respects the 400 s time budget.
# --------------------------------------------------------------

# ------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.utils.extmath import randomized_svd
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# Helper functions (all top‑level, no closures)
# ------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Smoothly compress very small positive entries while leaving larger ones unchanged.
    The map  x → x²/(x+β) reduces Poisson NLL for near‑zero predictions.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12):
    """
    Standard‑scale each gene (column) to unit variance.
    Zero‑variance columns are left unchanged (scale = 1).
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """
    Robust per‑gene scaling using the median absolute deviation (MAD).
    For genes with MAD≈0 we fall back to the standard deviation.
    """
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
    """
    Compute a weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay**i (i = 0 … n_iter).  When weight_decay=1.0
    the average reduces to an un‑weighted mean (the original MAGIC).
    """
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
    # re‑normalize rows to keep the diffusion‑normalisation invariant
    row_sums = X_approx.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return X_approx / row_sums
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# Main denoising function
# ------------------------------------------------------------------
def magic_denoise(X, **kwargs):
    """
    Denoise raw scRNA‑seq count matrix with an improved MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    kwargs (optional, all have defaults)
    ------------------------------------
    knn               : int, default 15
        Number of nearest neighbours for graph construction.
    t                 : int, default 5
        Number of diffusion steps (larger → smoother).
    n_pca             : int, default 50
        Dimensionality of PCA used internally by graphtools.
    solver            : {"approximate","exact"}, default "approximate"
        Use the Nystrom approximation (fast) or exact diffusion.
    decay             : float, default 0.5
        Decay parameter for the affinity kernel.
    knn_max           : int or None, default None (=> 3*knn)
        Upper bound on neighbours considered during graph building.
    random_state      : int or None, default None
        Random seed for reproducibility (graph and SVD).
    n_jobs            : int, default 2
        Number of CPU cores to use (graph construction & diffusion).
    beta_shrink       : float, default 0.10
        Strength of the post‑processing shrinkage   x → x²/(x+β).
        Set to 0 to disable shrinkage.
    alpha             : float, default 0.60
        Base proportion of diffused signal for detected genes (0‑1).
    gamma             : float, default 1.0
        Exponent on detection fraction.
    scale_features    : bool, default True
        Whether to scale genes before graph construction.
    robust_scale      : bool, default True
        Use MAD‑based scaling (more robust) if True, otherwise std scaling.
    diffusion_weight_decay : float, default 1.0
        Exponential weighting factor for the diffusion trajectory.
        1.0 → uniform averaging (classic MAGIC).
    svd_dim           : int, default 80
        Number of components for the optional low‑rank reconstruction.
        Set to 0 to skip this step.
    svd_random_state  : int or None, default None
        Random seed for the low‑rank SVD.
    offset            : float, default 0.5
        Offset for the Freeman–Tukey (√) variance‑stabilising transform.
    verbose           : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # Extract hyper‑parameters (fallback to the values above)
    # ------------------------------------------------------------------
    knn = kwargs.get('knn', 15)
    t = kwargs.get('t', 5)
    n_pca = kwargs.get('n_pca', 50)
    solver = kwargs.get('solver', 'approximate')
    decay = kwargs.get('decay', 0.5)
    knn_max = kwargs.get('knn_max', None)
    random_state = kwargs.get('random_state', None)
    n_jobs = kwargs.get('n_jobs', 2)
    beta_shrink = kwargs.get('beta_shrink', 0.10)
    alpha = kwargs.get('alpha', 0.60)
    gamma = kwargs.get('gamma', 1.0)
    scale_features = kwargs.get('scale_features', True)
    robust_scale = kwargs.get('robust_scale', True)
    diffusion_weight_decay = kwargs.get('diffusion_weight_decay', 1.0)
    svd_dim = kwargs.get('svd_dim', 80)
    svd_random_state = kwargs.get('svd_random_state', None)
    offset = kwargs.get('offset', 0.5)
    verbose = kwargs.get('verbose', False)

    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform – Freeman–Tukey (√(x+offset))
    # ------------------------------------------------------------------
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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose the matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nystrom‑approximated data matrix (fast)
        data = graph.data_nu
    else:
        # Exact diffusion – use the full data matrix
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse and combine diffusion steps (weighted average)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data, diff_op, n_iter=t, weight_decay=diffusion_weight_decay
        )
    # else: keep the original data (no diffusion)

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
    # 8️⃣  Gene‑wise detection fractions and adaptive diffusion weight
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)          # shape (n_genes,)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)

    weight_gene = alpha * np.power(detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # ∈[0,1]
    wg = weight_gene[None, :]                     # (1, n_genes) for broadcasting

    # ------------------------------------------------------------------
    # 9️⃣  Zero‑aware blending of raw and diffused √‑values
    # ------------------------------------------------------------------
    nonzero_mask = X_arr > 0
    blended_sqrt = np.empty_like(X_sqrt)

    # blend only where the original entry is non‑zero
    blended_sqrt[nonzero_mask] = (1.0 - wg) * X_sqrt[nonzero_mask] + wg * diffused_sqrt[nonzero_mask]
    # for true zeros we keep the diffused estimate directly
    blended_sqrt[~nonzero_mask] = diffused_sqrt[~nonzero_mask]

    # ------------------------------------------------------------------
    # 🔟  Library‑size normalisation (rows → sum = 1) – keep √‑scale
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )  # rows sum to 1, libsize_sqrt = row‑wise sum of √‑values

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
    # 1️⃣2️⃣ Inverse Freeman–Tukey transform + restore original library size
    # ------------------------------------------------------------------
    #   sqrt values = rows that sum to libsize_sqrt → multiply back
    sqrt_recon = blended_norm * libsize_sqrt[:, None]

    #   Proper inverse of √(x+offset)  →  x̂ = (sqrt̂)² – offset
    denoised = np.square(sqrt_recon) - offset
    np.maximum(denoised, 0, out=denoised)   # ensure non‑negative

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Optional shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (beta={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
# ------------------------------------------------------------------
