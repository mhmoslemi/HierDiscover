# ----------------------------------------------------------------------
#  Adaptive‑depth MAGIC with Anscombe VST
# ----------------------------------------------------------------------
#  This version improves the original implementation by
#   • using the Anscombe variance‑stabilising transform,
#   • diffusing the *full* transformed matrix (no Nystrom back‑transform),
#   • keeping the “reverse‑normalisation” order required for the Poisson constraint.
#
#  Dependencies (all allowed):
#      numpy, scipy, scprep, graphtools, scanpy
# ----------------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from typing import Tuple


# ----------------------------------------------------------------------
#  Helper functions (all top‑level – required by the rules)
# ----------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied.
    Zero entries stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Standard‑deviation scaling (unit variance)."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_mad(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """MAD‑based scaling (more robust to outliers)."""
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    scale = mad * 1.4826               # Gaussian conversion factor
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _cell_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """
    Per‑cell blending weight α based on the fraction of zeros.
    Cells with many zeros receive a larger α (more smoothing).
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)          # (cells,)
    median_zero = np.median(zero_frac)

    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero

    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform: y = 2·√(x + 3/8)."""
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe(Y: np.ndarray) -> np.ndarray:
    """Exact inverse of the Anscombe transform: x = (y/2)² – 3/8."""
    return (Y / 2.0) ** 2 - 3.0 / 8.0


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    alpha: float = 0.4,
    beta_shrink: float = 0.0,
    robust_scale: bool = True,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    transform: str = "anscombe",   # “anscombe” (default) or “sqrt”
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an adaptive‑depth diffusion
    (MAGIC‑style) with the Anscombe VST.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Parameters forwarded to :class:`graphtools.Graph`.

    alpha : float, default 0.4
        Baseline blending weight between raw and diffused signal
        (per‑cell version is computed when ``dropout_alpha=True``).

    beta_shrink : float, default 0.0
        Strength of the “shrink‑small‑values” post‑processing.
        Set to 0 to disable it (recommended for best MSE).

    robust_scale : bool, default True
        Use MAD‑based gene scaling for graph construction (more robust than `std`).

    dropout_alpha : bool, default True
        Compute the per‑cell blending weight from the dropout fraction.

    max_alpha, min_alpha
        Bounds for the adaptive per‑cell α.

    transform : {“anscombe”, “sqrt”}, default “anscombe”
        Which variance‑stabilising transform to use.  The Anscombe transform is
        preferred because it gives a tighter Gaussian approximation for Poisson
        data.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Load data as a dense float matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] input shape =", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Anscombe or simple sqrt)
    # ------------------------------------------------------------------
    if transform == "anscombe":
        X_trans = _anscombe_transform(X_arr)          # 2·√(x + 3/8)
    else:   # fallback to plain sqrt
        X_trans = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Gene‑wise scaling **only** for graph construction
    # ------------------------------------------------------------------
    if robust_scale:
        X_for_graph, _ = _scale_features_mad(X_trans)
        if verbose:
            print("[magic_denoise] robust (MAD) scaling used for graph")
    else:
        X_for_graph, _ = _scale_features_std(X_trans)
        if verbose:
            print("[magic_denoise] standard‑deviation scaling used for graph")

    # ------------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on the scaled transformed space
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_for_graph,
        n_pca=n_pca if X_for_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op: sp.spmatrix = graph.diff_op  # row‑stochastic (sparse CSR)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion depths – short (t_small) and long (t_large)
    # ------------------------------------------------------------------
    t_small = max(1, int(np.floor(t * 0.5)))
    t_large = max(1, int(np.ceil(t * 1.5)))
    if t_large == t_small:
        t_large += 1
    if verbose:
        print(f"[magic_denoise] diffusion steps – small: {t_small}, large: {t_large}")

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* transformed matrix (no low‑dim embedding)
    # ------------------------------------------------------------------
    #   diff_small = P^{t_small}·X_trans
    #   diff_large = P^{t_large}·X_trans
    #   Both are dense (cells × genes)
    # ------------------------------------------------------------------
    diff_small = X_trans.copy()
    for _ in range(t_small):
        diff_small = diff_op.dot(diff_small)

    diff_large = diff_small.copy()                     # already P^{t_small}
    for _ in range(t_large - t_small):
        diff_large = diff_op.dot(diff_large)

    # ------------------------------------------------------------------
    # 6️⃣  Per‑cell depth weight (more smoothing for high‑dropout cells)
    # ------------------------------------------------------------------
    zero_frac = np.mean(X_arr == 0, axis=1)           # (cells,)
    median_zero = np.median(zero_frac)
    max_zero = np.max(zero_frac)

    if max_zero - median_zero > 0:
        depth_weight = (zero_frac - median_zero) / (max_zero - median_zero)
        depth_weight = np.clip(depth_weight, 0.0, 1.0)
    else:
        depth_weight = np.zeros_like(zero_frac)

    depth_weight_col = depth_weight[:, None]         # broadcast as column vector

    # ------------------------------------------------------------------
    # 7️⃣  Combine the two diffusions in gene‑space
    # ------------------------------------------------------------------
    data_comb = (1.0 - depth_weight_col) * diff_small + depth_weight_col * diff_large

    # ------------------------------------------------------------------
    # 8️⃣  Blend raw transformed signal with the diffused signal (per‑cell α)
    # ------------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        blended_trans = X_trans + cell_alpha[:, None] * (data_comb - X_trans)
        if verbose:
            print("[magic_denoise] adaptive per‑cell blending applied")
    else:
        alpha_clipped = np.clip(float(alpha), 0.0, 1.0)
        blended_trans = (1.0 - alpha_clipped) * X_trans + alpha_clipped * data_comb
        if verbose:
            print(f"[magic_denoise] scalar blending (α={alpha_clipped:.3f})")

    # ------------------------------------------------------------------
    # 9️⃣  Library‑size normalisation *in the transformed space*
    # ------------------------------------------------------------------
    #   rows are rescaled to sum = 1 (same convention used by the benchmark)
    # ------------------------------------------------------------------
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_trans, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 🔟  Inverse variance‑stabilising transform and restore original library size
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1)          # original total UMI per cell   (shape: cells,)
    safe_libsize = np.where(libsize == 0, 1.0, libsize)

    #   y_scaled = (row‑normed transformed values) × original library size
    y_scaled = blended_norm * safe_libsize[:, None]

    if transform == "anscombe":
        denoised = _inverse_anscombe(y_scaled)
    else:
        denoised = np.square(y_scaled)          # inverse sqrt

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Clip tiny negatives (numerical noise) to zero
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Optional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] applying shrinkage with β={beta_shrink:.5g}")
        denoised = _shrink_small_values(denoised, float(beta_shrink))

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Return the denoised matrix (same shape as the input)
    # ------------------------------------------------------------------
    return denoised
