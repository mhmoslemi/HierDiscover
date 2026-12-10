# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
import scipy.sparse as sp
from typing import Tuple, Optional
from sklearn.decomposition import TruncatedSVD


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    Transformation   x  →  x² / (x + β)    for x > 0
    Zero entries stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_center_features_std(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Standard‑deviation scaling with centering.

    Returns (scaled, scale, centre).
    """
    centre = np.mean(X, axis=0)
    X_centered = X - centre
    std = np.std(X_centered, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X_centered / scale
    return X_scaled, scale, centre


def _scale_center_features_mad(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Median‑absolute‑deviation (MAD) scaling with centering.
    """
    centre = np.median(X, axis=0)
    X_centered = X - centre
    mad = np.median(np.abs(X_centered), axis=0)
    # Approximate σ under Gaussian assumption
    scale = mad * 1.4826
    scale[scale < eps] = 1.0
    X_scaled = X_centered / scale
    return X_scaled, scale, centre


def _diffuse_data(data, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Repeatedly apply the diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _cell_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """
    Adaptive per‑cell blending weight α.

    Cells with many zero entries (high dropout) receive a larger α,
    i.e. they are smoothed more strongly.
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)          # (n_cells,)
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero
    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def _low_rank_approximation(
    X: np.ndarray,
    n_components: int = 30,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Truncated SVD reconstruction (dense data only).

    Returns a low‑rank approximation of ``X`` with the same shape.
    """
    n_cells, n_genes = X.shape
    # nothing to do if the requested rank is too large or non‑positive
    max_rank = min(n_cells, n_genes) - 1
    if n_components <= 0 or n_components >= max_rank:
        return X

    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        n_iter=5,
        random_state=random_state,
    )
    X_low = svd.fit_transform(X)                # (n_cells, n_components)
    X_approx = svd.inverse_transform(X_low)     # (n_cells, n_genes)
    # Numerical noise may create slight negatives – clamp them.
    np.maximum(X_approx, 0, out=X_approx)
    return X_approx


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    beta_shrink: float = -1.0,
    alpha: float = 0.3,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    robust_scale: bool = True,
    center: bool = True,
    vst_eps: float = 3.0 / 8.0,
    n_components: int = 30,
    zero_thr: float = 0.5,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‐style
    diffusion with a low‑rank post‑processing step.

    The pipeline (mirroring the proven “reverse‑normalisation” MAGIC) is:

    1️⃣  Anscombe variance‑stabilising transform (VST) – √(x + ε)
    2️⃣  Optional per‑gene centering (median) and robust scaling (MAD)
    3️⃣  Build a k‑NN graph on the scaled VST data (graphtools)
    4️⃣  Diffuse the data ``t`` steps with the row‑stochastic operator
    5️⃣  **Low‑rank reconstruction** of the diffused feature matrix
    6️⃣  Undo scaling + centering → back to VST space
    7️⃣  Per‑cell dropout‑aware blending of raw‑VST and diffused‑VST
    8️⃣  Library‑size normalisation **in VST space**
    9️⃣  Inverse VST (square) → denoised counts
   🔟  Adaptive shrinkage of tiny positives (β‑shrinkage)
   1️⃣1️⃣  Optional hard‑thresholding of near‑zero counts

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`.

    beta_shrink : float, default -1.0
        If ≥0: constant β for shrinkage of very small values.
        If <0: adaptive β – the 5‑th percentile of positive denoised values.

    alpha : float, default 0.3
        Baseline blending weight (0 → no diffusion, 1 → full diffusion).

    dropout_alpha : bool, default True
        Compute per‑cell α from dropout fraction.

    robust_scale, center : bool, default True / True
        Median‑centering and MAD‑based scaling (more robust).

    vst_eps : float, default 3/8
        Constant added inside the Anscombe transform.

    n_components : int, default 30
        Number of singular vectors kept in the low‑rank reconstruction
        (should be << min(n_cells, n_genes) for denoising).

    zero_thr : float, default 0.5
        After inverse VST, values smaller than this are forced to zero.
        Set to 0 to disable hard‑thresholding.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] input shape :", X_arr.shape)

    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣ Anscombe VST: y = √(x + ε)
    # --------------------------------------------------------------
    X_vst = np.sqrt(X_arr + vst_eps)

    # --------------------------------------------------------------
    # 2️⃣ Optional per‑gene centering + scaling
    # --------------------------------------------------------------
    if robust_scale:
        if center:
            X_scaled, gene_scale, gene_center = _scale_center_features_mad(X_vst)
        else:
            # only scale, no centering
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
    # 3️⃣ Build k‑NN graph on the scaled VST data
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
    # 4️⃣ Choose matrix that will be diffused (exact vs Nystrom)
    # --------------------------------------------------------------
    if solver == "approximate":
        # ``data_nu`` holds the Nystrom‑projected low‑dimensional data
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣ Diffuse for ``t`` steps
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣ If using Nystrom, map back to gene space
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣ Low‑rank reconstruction (high‑frequency noise removal)
    # --------------------------------------------------------------
    diffused_scaled = _low_rank_approximation(
        diffused_scaled, n_components=n_components, random_state=random_state
    )
    if verbose:
        print("[magic_denoise] low‑rank ({} components) reconstruction applied".format(n_components))

    # --------------------------------------------------------------
    # 8️⃣ Undo gene‑wise scaling (and centering) → back to VST space
    # --------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale + gene_center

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
        blended_vst = X_vst + cell_alpha[:, None] * (diffused_vst - X_vst)
        if verbose:
            print("[magic_denoise] per‑cell dropout‑aware blending applied")
    else:
        cell_alpha = np.clip(alpha, 0.0, 1.0)
        blended_vst = (1.0 - cell_alpha) * X_vst + cell_alpha * diffused_vst
        if verbose:
            print("[magic_denoise] scalar blending (α={:.3f})".format(cell_alpha))

    # --------------------------------------------------------------
    # 🔟 Library‑size normalisation in VST space (rows → sum = 1)
    # --------------------------------------------------------------
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=True
    )
    # rows now sum to 1 (still in sqrt‑space)

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Inverse VST + restore original library size
    # --------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)            # (n_cells,)
    safe_original_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    denoised = np.square(blended_norm) * safe_original_libsize[:, None]

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Adaptive shrinkage of tiny positives (β‑shrinkage)
    # --------------------------------------------------------------
    if beta_shrink < 0:
        # Adaptive β: 5‑th percentile of the positive denoised values
        pos_vals = denoised[denoised > 0]
        if pos_vals.size == 0:
            beta = 0.0
        else:
            beta = np.quantile(pos_vals, 0.05)
        if verbose:
            print("[magic_denoise] adaptive β‑shrink (β={:.5g})".format(beta))
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print("[magic_denoise] applying β‑shrink (β={:.5g})".format(beta))
        denoised = _shrink_small_values(denoised, beta)

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Optional hard‑thresholding of near‑zero counts
    # --------------------------------------------------------------
    if zero_thr > 0:
        low_mask = denoised < zero_thr
        if verbose and low_mask.any():
            n_low = low_mask.sum()
            print("[magic_denoise] zero‑thresholding {} values (< {:.2f})".format(n_low, zero_thr))
        denoised[low_mask] = 0.0

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Clip any remaining negatives and return
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    return denoised
