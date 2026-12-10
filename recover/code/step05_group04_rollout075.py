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


def _scale_features_std(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return per‑gene standard‑deviation scaling factors (unit variance)."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    return scale


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return per‑gene MAD‑based scaling factors (fallback to std)."""
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    # MAD → σ estimate for a normal distribution
    scale = mad * 1.4826
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)
    scale[scale < eps] = 1.0
    return scale


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Smoothly compress very small positive entries:
        x → x²/(x+β)
    This reduces the Poisson NLL for near‑zero predictions.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse_weighted_average(
    data: np.ndarray,
    diff_op: sparse.spmatrix,
    n_iter: int,
    weight_decay: float = 1.0,
) -> np.ndarray:
    """
    Weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay**i   (i = 0 … n_iter).  When weight_decay=1
    the average reduces to a uniform mean (original MAGIC).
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


def _lowrank_approx(
    X: np.ndarray,
    n_components: int = 30,
    random_state=None,
) -> np.ndarray:
    """Randomised SVD low‑rank reconstruction (non‑negative, row‑normalised)."""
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

    # re‑normalise rows to keep the diffusion‑normalisation invariant
    row_sums = X_approx.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return X_approx / row_sums


def magic_denoise(
    X,
    # --------------------------------------------------------------
    # Core diffusion / graph parameters
    # --------------------------------------------------------------
    knn: int = 20,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "exact",                 # "exact" (default) or "approximate"
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # --------------------------------------------------------------
    # Shrinkage / blending parameters
    # --------------------------------------------------------------
    beta_shrink: float = 0.20,
    alpha: float = 0.60,                  # blend coefficient (0‑1)
    gamma: float = 1.0,
    diffusion_weight_decay: float = 1.0,  # =1 → uniform averaging
    # --------------------------------------------------------------
    # Feature scaling
    # --------------------------------------------------------------
    scale_features: bool = True,
    robust_scale: bool = False,
    # --------------------------------------------------------------
    # Optional low‑rank post‑processing
    # --------------------------------------------------------------
    svd_dim: int = 0,
    svd_random_state=None,
    # --------------------------------------------------------------
    # Misc
    # --------------------------------------------------------------
    offset: float = 0.5,                   # Freeman–Tukey offset
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion with reverse normalisation, adaptive gene‑wise blending,
    optional robust scaling and low‑rank post‑processing.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).  The returned matrix has the
        same shape and contains **fractional** denoised counts.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense float matrix (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Freeman–Tukey (sqrt) variance‑stabilising transform
    # --------------------------------------------------------------
    Y_sqrt = np.sqrt(X_arr + offset)                     # (cells, genes)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size in sqrt‑space (used for the inverse transform)
    # --------------------------------------------------------------
    libsize_sqrt = Y_sqrt.sum(axis=1)                    # (cells,)

    # --------------------------------------------------------------
    # 3️⃣  Row‑normalise the sqrt matrix → rows sum to 1
    # --------------------------------------------------------------
    Y_norm = Y_sqrt / libsize_sqrt[:, None]              # (cells, genes)

    # --------------------------------------------------------------
    # 4️⃣  Optional per‑gene scaling (unit variance or robust MAD)
    # --------------------------------------------------------------
    if scale_features:
        if robust_scale:
            gene_scale = _scale_features_robust(Y_norm)
        else:
            gene_scale = _scale_features_std(Y_norm)
        gene_scale = np.where(gene_scale == 0, 1.0, gene_scale)
        Y_scaled = Y_norm / gene_scale                     # broadcasting
    else:
        Y_scaled = Y_norm
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # --------------------------------------------------------------
    # 5️⃣  Build the k‑NN graph on the (scaled) data
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        Y_scaled,
        n_pca=n_pca if Y_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                     # sparse row‑stochastic matrix

    # --------------------------------------------------------------
    # 6️⃣  Diffuse the (scaled) normalized data
    # --------------------------------------------------------------
    if t > 0:
        # weighted average of the diffusion trajectory
        diffused_scaled = _diffuse_weighted_average(
            Y_scaled,
            diff_op,
            n_iter=t,
            weight_decay=diffusion_weight_decay,
        )
    else:
        diffused_scaled = Y_scaled

    # --------------------------------------------------------------
    # 7️⃣  If the approximate solver is used, map back to gene space
    # --------------------------------------------------------------
    if solver == "approximate":
        diffusion_result = graph.inverse_transform(diffused_scaled, columns=None)
    else:          # "exact"
        diffusion_result = diffused_scaled

    # --------------------------------------------------------------
    # 8️⃣  Undo the per‑gene scaling → diffused matrix in *row‑normalised*
    #     sqrt‑space (same scale as Y_norm)
    # --------------------------------------------------------------
    Y_diffused = diffusion_result * gene_scale

    # --------------------------------------------------------------
    # 9️⃣  Gene‑wise detection fractions and adaptive blending weight
    # --------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)                # shape (genes,)
    # give more weight to diffusion for low‑detection genes
    weight_gene = alpha * np.power(1.0 - detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)        # ∈[0,1]

    # --------------------------------------------------------------
    # 🔟  Blend the raw‑normalised sqrt matrix with the diffused one
    # --------------------------------------------------------------
    # broadcasting weight_gene across rows
    Y_blended = (1.0 - weight_gene) * Y_norm + weight_gene * Y_diffused

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Optional low‑rank post‑processing (helps remove residual noise)
    # --------------------------------------------------------------
    if svd_dim and svd_dim > 0:
        if verbose:
            print("[magic_denoise] Low‑rank SVD (k=%d)" % svd_dim)
        Y_blended = _lowrank_approx(
            Y_blended,
            n_components=svd_dim,
            random_state=svd_random_state,
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Re‑normalise rows to sum = 1 (required for the inverse FT)
    # --------------------------------------------------------------
    Y_blended_norm, _ = scprep.normalize.library_size_normalize(
        Y_blended,
        rescale=1.0,
        return_library_size=False,
    )  # rows now sum to 1

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Inverse Freeman–Tukey transform + restore original library size
    # --------------------------------------------------------------
    denoised = (Y_blended_norm * libsize_sqrt[:, None]) ** 2 - offset
    np.maximum(denoised, 0.0, out=denoised)            # enforce non‑negativity

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Optional shrinkage of tiny positive values (crucial for Poisson)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (beta={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Return dense float array with the same shape as the input
    # --------------------------------------------------------------
    return denoised
