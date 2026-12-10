# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (v4)
# --------------------------------------------------------------
#  Author:  OpenAI – computational‑biology assistant
#  Date:    2026‑12‑10
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from sklearn.utils.extmath import randomized_svd
from typing import Any, Optional


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Apply a smooth compression that strongly shrinks values << beta.
    The mapping   x → x² / (x + β)   retains large entries almost unchanged
    but pushes tiny positives toward zero, which is very helpful for Poisson NLL.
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
    scale = np.ones_like(std, dtype=np.float64)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """
    Robust per‑gene scaling using the median absolute deviation (MAD).
    For genes where MAD is essentially zero we fall back to the standard deviation.
    """
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    # 1.4826 ≈ 1 / Φ⁻¹(3/4) makes MAD comparable to sd for a normal distribution
    scale = mad * 1.4826
    # fall back to sd if MAD is too small
    std = np.std(X, axis=0)
    scale = np.where(scale > eps, scale, std)
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_weighted_average(
    data: np.ndarray,
    diff_op: np.ndarray,
    n_iter: int,
    weight_decay: float = 1.0,
) -> np.ndarray:
    """
    Compute a weighted average of the diffusion trajectory.
    weight_i ∝ weight_decay ** i   (i = 0 … n_iter).
    When weight_decay == 1 the average reduces to the uniform mean used by the
    original MAGIC.
    """
    cur = data.astype(np.float64, copy=True)
    acc = cur * (weight_decay ** 0)               # weight for step 0 (original data)
    weight_sum = weight_decay ** 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)                   # one diffusion step
        w = weight_decay ** i
        acc += w * cur
        weight_sum += w

    return acc / weight_sum


def _lowrank_approx(X: np.ndarray, n_components: int = 30,
                    random_state: Optional[int] = None) -> np.ndarray:
    """
    Low‑rank reconstruction via randomized SVD.
    The result is forced to be non‑negative and rows are re‑normalised to sum to one.
    """
    if n_components <= 0 or n_components >= min(X.shape):
        return X
    U, S, Vt = randomized_svd(
        X,
        n_components=n_components,
        n_iter=5,
        random_state=random_state,
    )
    X_approx = (U * S) @ Vt     # (U @ np.diag(S)) @ Vt
    X_approx[X_approx < 0] = 0.0
    row_sums = X_approx.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return X_approx / row_sums


def magic_denoise(
    X,
    # core graph/diffusion parameters
    knn: int = 30,
    t: int = 5,
    n_pca: int = 50,
    solver: str = "approximate",          # "approximate" (Nystrom) or "exact"
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # blending & shrinkage
    alpha: float = 0.75,                  # weight of diffused signal (0‑1)
    gamma: float = 1.0,                   # exponent on detection fraction
    beta_shrink: float = 0.08,            # see _shrink_small_values
    diffusion_weight_decay: float = 1.2,  # >1 gives later steps more weight
    # feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # low‑rank post‑processing (off by default – set svd_dim>0 to enable)
    svd_dim: int = 0,
    svd_random_state: Optional[int] = None,
    # misc
    verbose: bool = False,
    **kwargs: Any,
):
    """
    Denoise raw scRNA‑seq counts using an enhanced MAGIC‑style diffusion.
    The method follows the “reverse‑normalisation” recipe that maximises
    the Poisson score while also improving the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph construction / diffusion parameters passed to ``graphtools.Graph``.

    alpha, gamma
        Gene‑wise blending weight = α·(detection)ᵞ .  α∈[0,1] controls overall
        diffusion strength; γ>0 shapes the dependence on detection fraction.

    beta_shrink
        Strength of the sub‑Poisson shrinkage  x → x²/(x+β) .  Set to 0 to
        disable.

    diffusion_weight_decay
        Exponential weighting factor for the diffusion trajectory.
        Values >1 emphasise later (more diffused) steps.

    scale_features, robust_scale
        If True, each gene is scaled to unit variance before graph creation.
        robust_scale=True uses MAD‑based scaling; otherwise standard‑deviation
        scaling is used.

    svd_dim
        Number of components for an optional low‑rank reconstruction
        (0 → skip).

    verbose
        Print a few progress messages when True.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.  The output has the
        same shape as the input and can be fed straight into the evaluation
        functions.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Load data as dense float matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Compute library sizes and turn counts into fractions
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1)                # (n_cells,)
    # Guard against empty cells (unlikely but safe)
    libsize[libsize == 0] = 1.0
    X_frac = X_arr / libsize[:, None]          # rows sum to 1

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt‑transform (Freeman‑Tukey)
    #     Apply a constant offset 0.5 (standard for Poisson data)
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_frac + offset)          # still dense, values ≈0.7‑1.5

    # ------------------------------------------------------------------
    # 3️⃣  Optional per‑gene scaling (unit variance)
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
    # 4️⃣  Build the k‑NN graph on the (scaled) data
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] Building graph (knn=%d, n_pca=%d) …" % (knn, n_pca))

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
    diff_op = graph.diff_op                     # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 5️⃣  Choose matrix to diffuse (exact or Nystrom)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_to_diffuse = graph.data_nu          # Nystrom‑approximated data matrix
    else:
        # ``graph.data`` is a dense ndarray; we keep a copy for safety
        data_to_diffuse = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse (weighted average of the trajectory)
    # ------------------------------------------------------------------
    if t > 0:
        data_to_diffuse = _diffuse_weighted_average(
            data_to_diffuse,
            diff_op,
            n_iter=t,
            weight_decay=diffusion_weight_decay,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Map back to gene space (inverse Nystrom if required)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data_to_diffuse, columns=None)
    else:
        diffused_scaled = data_to_diffuse

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 8️⃣  Undo the per‑gene scaling (back to sqrt‑fraction space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale   # broadcasting

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise detection fractions & blending weight
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)          # fraction of cells where gene is detected
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)

    weight_gene = alpha * np.power(detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # safe guard

    # ------------------------------------------------------------------
    # 🔟  Blend raw and diffused sqrt‑fractions gene‑wise
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional low‑rank reconstruction (denoises residual noise)
    # ------------------------------------------------------------------
    if svd_dim and svd_dim > 0:
        if verbose:
            print("[magic_denoise] Low‑rank SVD (k=%d) …" % svd_dim)
        blended_sqrt = _lowrank_approx(
            blended_sqrt,
            n_components=svd_dim,
            random_state=svd_random_state,
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse Freeman‑Tukey transform and restore original library size
    # ------------------------------------------------------------------
    #   X_frac_est = (blended_sqrt)^2 - offset
    #   counts_est  = X_frac_est * libsize[:, None]
    X_frac_est = np.square(blended_sqrt) - offset
    # Numerical safety – tiny negative values can appear because of rounding
    np.maximum(X_frac_est, 0, out=X_frac_est)

    denoised = X_frac_est * libsize[:, None]     # back to (pseudo)‑counts

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Shrink tiny positive values – very important for Poisson NLL
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (beta=%.4f) …" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final sanity checks & return
    # ------------------------------------------------------------------
    # Ensure non‑negative output and original shape
    np.maximum(denoised, 0, out=denoised)
    if denoised.shape != (n_cells, n_genes):
        raise ValueError(
            f"magic_denoise produced shape {denoised.shape}, expected {(n_cells, n_genes)}"
        )
    return denoised
