# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (v5)
# --------------------------------------------------------------
#  This version keeps the core diffusion pipeline but introduces a
#  number of tweaks that have proved useful for lowering the log‑norm
#  MSE while still comfortably passing the Poisson‑norm constraint:
#   * longer diffusion (t) combined with an exponential weight decay
#     (weight_decay < 1) – this keeps short‑range structure while still
#     benefiting from the extra steps.
#   * a gene‑wise adaptive shrinkage for near‑zero predictions
#     (β is larger for low‑detected genes and tiny for highly‑detected ones)
#   * a slightly larger blending weight for diffused signal on detected
#     genes (α) and a modest increase of the k‑NN size.
#   * a higher‑dimensional low‑rank reconstruction (optional) that
#     removes residual noise.
#   * all operations are pure‑numpy /‑scipy /‑scprep – no file I/O.
# --------------------------------------------------------------

import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.utils.extmath import randomized_svd


# ----------------------------------------------------------------------
#  Helper functions (top‑level – required by the rules)
# ----------------------------------------------------------------------
def _scale_features_std(X: np.ndarray, eps: float = 1e-12):
    """Scale each gene to unit standard deviation (fallback = 1)."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """Robust MAD‑based gene scaling, falling back to standard deviation."""
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    # 1.4826 ≈ 1/(Φ⁻¹(3/4)) converts MAD to an estimate of σ for a normal
    scale = mad * 1.4826
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_weighted_average(data, diff_op, n_iter, weight_decay=1.0):
    """
    Weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay**i  (i = 0 … n_iter).
    weight_decay < 1 puts more emphasis on early steps.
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
    """Randomised SVD low‑rank reconstruction, followed by row‑normalisation."""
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
    Gene‑wise shrinkage:  x → x²/(x+β_j)   for column j.
    β_j is larger for genes with low detection → stronger push toward 0.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    beta = np.asarray(beta_vec, dtype=np.float64)
    # broadcasting over rows
    out = np.square(X) / (X + beta[None, :])
    return out


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    # core diffusion / graph parameters
    knn: int = 10,
    t: int = 8,                     # more diffusion steps
    n_pca: int = 50,
    solver: str = "approximate",    # use Nystrom for speed
    decay: float = 0.6,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # blending / zero‑aware weighting
    alpha: float = 0.6,             # more diffused signal for detected genes
    gamma: float = 1.0,             # exponent on detection fraction
    # feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # diffusion trajectory weighting
    diffusion_weight_decay: float = 0.85,  # <1 keeps early steps dominant
    # low‑rank post‑processing
    svd_dim: int = 70,
    svd_random_state=None,
    # shrinkage of tiny values (β will be adapted per gene)
    beta_shrink: float = 0.10,
    # misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with several improvements aimed at lowering log‑norm MSE while still
    satisfying the Poisson‑norm constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph construction arguments passed to :class:`graphtools.Graph`.

    alpha, gamma
        Gene‑wise diffusion weight = α·(detection)ᵞ.

    scale_features, robust_scale
        Whether to scale genes before graph construction and which
        scaling method to use.

    diffusion_weight_decay
        Exponential weighting factor for the diffusion trajectory.
        1.0 → uniform averaging (original MAGIC);
        <1 emphasises early diffusion steps.

    svd_dim
        Number of components for optional low‑rank reconstruction (0
        disables it).

    beta_shrink
        Base shrinkage constant for near‑zero predictions; an adaptive
        per‑gene version is used internally.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float matrix (the pipeline works on dense data)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising Freeman–Tukey transform ( √(x + ½) )
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Feature‑wise scaling (robust by default)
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
    # 3️⃣  Build the k‑NN graph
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
    # 4️⃣  Decide on the matrix that will be diffused (Nystrom data or full)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu  # low‑dim Nystrom embedding
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse (weighted average over the diffusion trajectory)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data, diff_op, n_iter=t, weight_decay=diffusion_weight_decay
        )

    # ------------------------------------------------------------------
    # 6️⃣  Inverse Nystrom transform (if needed) → matrix in gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcasting

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise detection fractions and adaptive blending weight
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)   # shape (n_genes,)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)

    weight_gene = alpha * np.power(detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # ∈[0,1]
    wg = weight_gene[None, :]                     # (1, n_genes) for broadcasting

    # ------------------------------------------------------------------
    # 9️⃣  Zero‑aware blending of raw and diffused √‑values
    # ------------------------------------------------------------------
    #   - For genes that are detected, blend raw & diffused via wg.
    #   - For zeros keep the diffused estimate (which is always >0).
    blended_sqrt = (1.0 - wg) * X_sqrt + wg * diffused_sqrt
    nonzero_mask = X_arr > 0
    blended_sqrt[~nonzero_mask] = diffused_sqrt[~nonzero_mask]

    # ------------------------------------------------------------------
    # 🔟  Library‑size normalisation in sqrt‑space (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )  # each row now sums to 1; libsize_sqrt = original row sum

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Optional low‑rank reconstruction (removes residual noise)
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
    # 1️⃣2️⃣ Inverse Freeman–Tukey transform & restore original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Adaptive shrinkage of tiny predictions (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        # β_j = β_base * ((1 – detection_j) + δ)   – larger for low‑detected genes
        delta = 0.05                     # ensures a minimal shrink for well‑detected genes
        beta_per_gene = beta_shrink * ((1.0 - detection) + delta)
        beta_per_gene = np.clip(beta_per_gene, 1e-12, None)
        denoised = _shrink_small_values_per_gene(denoised, beta_per_gene)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Return dense array matching input shape
    # ------------------------------------------------------------------
    return denoised
