# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v5)
# --------------------------------------------------------------
#  Author:  your‑name
#  Date:    2026‑12‑10
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.utils.extmath import randomized_svd
from typing import Tuple, Optional

# ----------------------------------------------------------------------
#  Helper functions
# ----------------------------------------------------------------------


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


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Robust per‑gene scaling using the median absolute deviation (MAD).
    For genes with MAD≈0 we fall back to the standard deviation.
    Returns the scaled matrix and the scaling vector (size = n_genes).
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


def _diffuse_weighted_average(
    data: np.ndarray,
    diff_op: sparse.spmatrix,
    n_iter: int,
    weight_decay: float = 1.0,
) -> np.ndarray:
    """
    Compute a weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay**i   (i = 0 … n_iter).  When weight_decay=1.0 the
    average reduces to an un‑weighted mean (the original MAGIC).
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


def _lowrank_approx(
    X: np.ndarray,
    n_components: int = 30,
    random_state: Optional[int] = None,
) -> np.ndarray:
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
    # re‑normalise rows to keep the diffusion‑normalisation invariant
    row_sums = X_approx.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return X_approx / row_sums


def _auto_knn_t(n_cells: int) -> Tuple[int, int]:
    """
    Heuristic for the number of neighbours (knn) and diffusion steps (t)
    that works well on typical PBMC‑sized data sets while staying fast.
    """
    # 5 % of the cells – but at least 5 and at most 30 neighbours
    knn = max(5, min(30, int(0.05 * n_cells)))
    # diffusion steps grow slowly with the log of the cell number
    t = max(2, min(10, int(np.log2(n_cells) // 2)))
    return knn, t


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # core diffusion parameters – defaults are chosen automatically
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # blending / shrinkage
    beta_shrink: float = 0.12,
    alpha: float = 0.6,          # proportion of diffused signal for detected genes
    gamma: float = 2.0,          # exponent on detection fraction (amplifies high‑detect genes)
    # feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,   # use robust (MAD) scaling by default
    # diffusion weighting – keep uniform averaging (weight_decay=1.0) but expose option
    diffusion_weight_decay: float = 1.0,
    # optional low‑rank post‑processing
    svd_dim: int = 80,
    svd_random_state: Optional[int] = None,
    # post‑processing tweaks
    zero_thresh: float = 0.05,    # values < this are forced to zero (helps Poisson)
    # misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix with an improved MAGIC‑style diffusion,
    zero‑aware blending, robust scaling and a small amount of post‑processing
    that is tuned for the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction arguments passed to :class:`graphtools.Graph`.

    beta_shrink : float (default 0.12)
        Strength of the post‑processing shrinkage  x → x²/(x+β).
        Set to 0 to disable shrinkage.

    alpha, gamma : float (default 0.6 / 2.0)
        Gene‑wise diffusion weight = α·detectionᵞ
        (α∈[0,1] , γ>0).  Larger γ reduces diffusion for low‑detect genes,
        which is beneficial for the Poisson loss.

    scale_features, robust_scale :
        Whether and how to scale genes before graph construction.

    diffusion_weight_decay :
        Exponential weighting factor for the diffusion trajectory.
        1.0 → uniform averaging (the classic MAGIC).

    svd_dim :
        Number of components for the optional low‑rank reconstruction.
        Set to 0 to skip this step.

    zero_thresh :
        After shrinkage, values smaller than this are forced to exactly 0.
        This strongly penalises false‑positive predictions for truly empty
        entries and improves the Poisson NLL.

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
    # 1️⃣  Pick sensible defaults for knn and t if they were not supplied
    # ------------------------------------------------------------------
    if knn is None or t is None:
        knn_auto, t_auto = _auto_knn_t(n_cells)
        knn = knn if knn is not None else knn_auto
        t = t if t is not None else t_auto
        if verbose:
            print(f"[magic_denoise] Auto‑selected knn={knn}, t={t}")

    # ------------------------------------------------------------------
    # 2️⃣  Preserve a few statistics that we will later reuse
    # ------------------------------------------------------------------
    # original per‑cell library sizes (sum of raw counts)
    orig_libsize = X_arr.sum(axis=1)          # shape (n_cells,)
    # detection fraction per gene (proportion of cells with a non‑zero count)
    detection = (X_arr > 0).mean(axis=0)      # shape (n_genes,)

    # ------------------------------------------------------------------
    # 3️⃣  Variance‑stabilising transform – Freeman–Tukey (√(x+½))
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 4️⃣  Optional per‑gene scaling (unit variance or robust MAD)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_robust(X_sqrt)
        else:
            # fall back to simple STD scaling if the user prefers it
            std = np.std(X_sqrt, axis=0, ddof=0)
            scale = np.where(std > 0, std, 1.0)
            X_scaled = X_sqrt / scale
            gene_scale = scale
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 5️⃣  Build the k‑NN graph on the (scaled) data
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
    # 6️⃣  Choose the matrix that will be diffused (approximate data matrix
    #     from Nystrom if we asked for “approximate”)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu               # Nystrom‑approximated data matrix
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse and combine diffusion steps (weighted average)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(
            data,
            diff_op,
            n_iter=t,
            weight_decay=diffusion_weight_decay,
        )
    # else: keep the original data (no diffusion)

    # ------------------------------------------------------------------
    # 8️⃣  Map back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 9️⃣  Undo the gene‑wise scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcasting

    # ------------------------------------------------------------------
    # 🔟  Gene‑wise detection fractions and adaptive diffusion weight
    # ------------------------------------------------------------------
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)
    weight_gene = alpha * np.power(detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # ∈[0,1]
    wg = weight_gene[None, :]                     # shape (1, n_genes) for broadcasting

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Zero‑aware blending of raw and diffused √‑values
    # ------------------------------------------------------------------
    #   • For entries that were observed (X>0) we blend raw and diffused values
    #   • For unobserved entries we keep only the diffused estimate
    nonzero_mask = X_arr > 0
    blended_sqrt = np.empty_like(X_sqrt)
    # observed entries -> blend
    blended_sqrt[nonzero_mask] = (1.0 - wg) * X_sqrt[nonzero_mask] + wg * diffused_sqrt[nonzero_mask]
    # zero entries -> pure diffused signal
    blended_sqrt[~nonzero_mask] = diffused_sqrt[~nonzero_mask]

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Library‑size normalisation (rows → sum = 1) in sqrt‑space
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )  # rows sum to 1, libsize_sqrt = sqrt(original library size)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Optional low‑rank reconstruction (denoises residual noise)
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
    # 1️⃣4️⃣  Inverse Freeman–Tukey transform + restore original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Optional shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (beta={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Hard threshold – forces very small numbers to exact zero
    # ------------------------------------------------------------------
    if zero_thresh > 0.0:
        small_mask = denoised < zero_thresh
        denoised[small_mask] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣7️⃣  Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
