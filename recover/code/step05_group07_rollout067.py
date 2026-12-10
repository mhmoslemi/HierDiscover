# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (self‑contained)
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scprep
import graphtools
from scipy import sparse
from scipy.sparse.linalg import eigs
from typing import Tuple, Optional


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving larger ones unchanged.

    Transformation:  x ↦ x² / (x + β)   for x > 0   (zero stays zero).

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger β gives stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_center_features_mad(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Median‑absolute‑deviation (MAD) scaling with optional centering.

    Returns the scaled matrix together with per‑gene scale and centre.
    """
    centre = np.median(X, axis=0)
    X_centered = X - centre
    mad = np.median(np.abs(X_centered), axis=0)
    # Approximate σ under Gaussian assumption
    scale = mad * 1.4826
    scale[scale < eps] = 1.0
    X_scaled = X_centered / scale
    return X_scaled, scale, centre


def _scale_center_features_std(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Classical standard‑deviation scaling with optional centering.
    """
    centre = np.mean(X, axis=0)
    X_centered = X - centre
    std = np.std(X_centered, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X_centered / scale
    return X_scaled, scale, centre


def _cell_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """
    Per‑cell blending weight α derived from dropout (zero) fraction.
    Cells with many zeros receive a larger α (more smoothing).
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)  # (n_cells,)
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero
    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def _diffuse_data(data: np.ndarray, diff_op: sparse.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` repeatedly (``n_iter`` times).
    ``data`` is a dense (cells × features) matrix.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _adaptive_t(
    diff_op: sparse.spmatrix,
    target_decay: float = 0.1,
    max_t: int = 8,
) -> int:
    """
    Estimate a diffusion time ``t`` such that the second eigenvalue
    λ₂ of the diffusion operator satisfies λ₂ᵗ < ``target_decay``.
    The value is capped at ``max_t`` (default 8) and never smaller than 1.
    """
    # ARPACK may occasionally fail – fall back to a minimal t=1.
    try:
        # Compute the two eigenvalues of largest magnitude.
        # ARPACK works on real matrices; we request 2 eigenpairs.
        evals, _ = eigs(diff_op, k=2, which="LM", maxiter=500, tol=1e-3)
        evals = np.real(evals)
        # Order by absolute magnitude descending.
        evals = np.sort(np.abs(evals))[::-1]  # λ₁ ≥ λ₂ ≥ …
        if evals.size < 2:
            return 1
        second = evals[1]
        # Guard against numerical issues.
        if second <= 0 or not np.isfinite(second):
            return 1
        # Solve λ₂ᵗ = target_decay  →  t = log(target_decay) / log(λ₂)
        t_est = int(np.ceil(np.log(target_decay) / np.log(second)))
        t_est = max(1, min(t_est, max_t))
        return t_est
    except Exception:
        # Any failure (e.g. convergence) falls back to the user‑provided t.
        return 1


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.4,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    robust_scale: bool = True,
    center: bool = True,
    vst_eps: float = 3.0 / 8.0,
    adaptive_t: bool = True,
    target_decay: float = 0.1,
    max_adaptive_t: int = 8,
    bias_correction: bool = True,
    scaling_after_inverse: bool = True,
    scaling_clip: float = 10.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with several practical refinements that improve MSE while keeping the
    Poisson‑loss constraint satisfied.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Passed directly to :class:`graphtools.Graph`.

    beta_shrink : float, default 0.08
        Baseline shrinkage strength applied to the final denoised matrix.
        If ``beta_shrink < 0`` the 5‑th percentile of the positive values
        is used automatically.

    alpha : float, default 0.4
        Baseline global blending weight (0 → no diffusion, 1 → full diffusion).
        Ignored when ``dropout_alpha=False``.

    dropout_alpha : bool, default True
        Whether to compute a per‑cell blending weight from dropout fraction.

    robust_scale, center
        Control gene‑wise scaling/centering before graph construction.

    vst_eps : float, default 3/8
        Additive constant for the Anscombe variance‑stabilising transform.

    adaptive_t : bool, default True
        If True, ignore the user supplied ``t`` and compute a diffusion
        time automatically from the spectrum of the diffusion operator.

    target_decay, max_adaptive_t
        Parameters governing the adaptive‑time estimation.

    bias_correction : bool, default True
        Use the exact inverse of the Anscombe transform (y² − ε) instead of
        a plain square.

    scaling_after_inverse : bool, default True
        After the inverse VST step, rescale each cell to its original
        library size (preserves per‑cell totals).

    scaling_clip : float, default 10.0
        Upper / lower bound for the per‑cell scaling factor when
        ``scaling_after_inverse`` is True (factor ∈ [1/clip, clip]).

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative
        and can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣ Anscombe variance‑stabilising transform (sqrt(x + ε))
    # --------------------------------------------------------------
    X_vst = np.sqrt(X_arr + vst_eps)

    # --------------------------------------------------------------
    # 2️⃣ Gene‑wise centering + robust scaling (MAD) or standard scaling
    # --------------------------------------------------------------
    if robust_scale:
        if center:
            X_scaled, gene_scale, gene_center = _scale_center_features_mad(X_vst)
        else:
            # skip centering, only scale around zero
            X_centered = X_vst
            mad = np.median(np.abs(X_centered), axis=0)
            gene_scale = mad * 1.4826
            gene_scale[gene_scale < 1e-12] = 1.0
            gene_center = np.zeros(n_genes, dtype=np.float64)
            X_scaled = X_centered / gene_scale
        if verbose:
            print("[magic_denoise] robust (MAD) scaling applied")
    else:
        if center:
            X_scaled, gene_scale, gene_center = _scale_center_features_std(X_vst)
        else:
            X_centered = X_vst
            std = np.std(X_centered, axis=0)
            gene_scale = np.where(std > 1e-12, std, 1.0)
            gene_center = np.zeros(n_genes, dtype=np.float64)
            X_scaled = X_centered / gene_scale
        if verbose:
            print("[magic_denoise] standard‑deviation scaling applied")

    # --------------------------------------------------------------
    # 3️⃣ Build k‑NN graph on the scaled VST data (graphtools)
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
    # 4️⃣ Choose diffusion time (adaptive or fixed)
    # --------------------------------------------------------------
    t_use = t
    if adaptive_t:
        t_adaptive = _adaptive_t(diff_op, target_decay=target_decay, max_t=max_adaptive_t)
        if verbose:
            print(f"[magic_denoise] adaptive diffusion steps: t={t_adaptive} (target_decay={target_decay})")
        # Never use less than the user‑specified minimum
        t_use = max(t, t_adaptive)

    # --------------------------------------------------------------
    # 5️⃣ Select the matrix that will be diffused (exact vs Nystrom)
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 6️⃣ Diffuse for ``t_use`` steps
    # --------------------------------------------------------------
    if t_use > 0:
        data = _diffuse_data(data, diff_op, t_use)

    # --------------------------------------------------------------
    # 7️⃣ Project back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 8️⃣ Undo gene‑wise scaling + centering → back to VST space
    # --------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale + gene_center  # (cells × genes)

    # --------------------------------------------------------------
    # 9️⃣ Per‑cell adaptive blending in VST space
    # --------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        # broadcast (n_cells,1) × (n_cells, n_genes)
        blended_vst = X_vst + cell_alpha[:, None] * (diffused_vst - X_vst)
        if verbose:
            print("[magic_denoise] per‑cell dropout‑aware blending applied")
    else:
        # scalar blending (original MAGIC behaviour)
        a = np.clip(alpha, 0.0, 1.0)
        blended_vst = (1.0 - a) * X_vst + a * diffused_vst
        if verbose:
            print(f"[magic_denoise] scalar blending (α={a:.3f})")

    # --------------------------------------------------------------
    # 🔟 Inverse Anscombe transform (with optional bias correction)
    # --------------------------------------------------------------
    if bias_correction:
        # Exact inverse: y² − ε
        denoised_pre = np.square(blended_vst) - vst_eps
    else:
        # Simple square (as in the original implementation)
        denoised_pre = np.square(blended_vst)

    np.maximum(denoised_pre, 0, out=denoised_pre)  # enforce non‑negativity

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Optional per‑cell library‑size rescaling (after inverse VST)
    # --------------------------------------------------------------
    if scaling_after_inverse:
        # original library sizes (sum of raw counts per cell)
        orig_libsize = X_arr.sum(axis=1)  # shape (n_cells,)

        # avoid division by zero – cells with no reads are set to zero after scaling
        zero_lib = orig_libsize == 0
        safe_libsize = np.where(zero_lib, 0.0, orig_libsize)

        row_sum = denoised_pre.sum(axis=1, keepdims=True)  # (n_cells,1)
        # If a row sum is exactly zero (unlikely because of sqrt‑eps), keep scaling factor = 0
        safe_row_sum = np.where(row_sum == 0, 1.0, row_sum)

        scaling_factor = safe_libsize[:, None] / safe_row_sum
        if scaling_clip is not None and scaling_clip > 0:
            lo = 1.0 / scaling_clip
            hi = scaling_clip
            scaling_factor = np.clip(scaling_factor, lo, hi)

        # Cells with original libsize = 0 should stay all‑zero
        scaling_factor[zero_lib, :] = 0.0

        denoised = denoised_pre * scaling_factor
    else:
        denoised = denoised_pre

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Adaptive shrinkage of very small positives
    # --------------------------------------------------------------
    if beta_shrink < 0:
        # Use the 5‑th percentile of the positive values as β
        pos_vals = denoised[denoised > 0]
        beta = np.quantile(pos_vals, 0.05) if pos_vals.size else 0.0
        if verbose:
            print(f"[magic_denoise] adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print(f"[magic_denoise] applying shrinkage (β={beta:.5g})")
        denoised = _shrink_small_values(denoised, beta)

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Final sanity checks & return
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)  # enforce non‑negativity once more
    return denoised
