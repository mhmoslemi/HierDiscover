# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scprep
import graphtools
from scipy import sparse
from typing import Tuple, Optional


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x > 0 the transformation  x ↦ x²/(x+β)  is applied.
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
        Same shape as ``X`` with shrunken values.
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

    Returns the scaled matrix, per‑gene scale and per‑gene centre.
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

    Returns the scaled matrix, per‑gene scale (≈ σ) and per‑gene centre
    (median).
    """
    centre = np.median(X, axis=0)
    X_centered = X - centre
    mad = np.median(np.abs(X_centered), axis=0)
    # Approximate σ under Gaussian assumption
    scale = mad * 1.4826
    scale[scale < eps] = 1.0
    X_scaled = X_centered / scale
    return X_scaled, scale, centre


def _diffuse_data(data: np.ndarray, diff_op: sparse.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` repeatedly (``n_iter`` times).

    Parameters
    ----------
    data : np.ndarray
        Data matrix (cells × features) that will be diffused.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused data matrix.
    """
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
    Compute a per‑cell blending weight α based on the fraction of drop‑outs
    (zeros).  Cells with many zeros receive a larger α (more smoothing).

    Parameters
    ----------
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        Original integer count matrix.
    base_alpha : float
        Global baseline α (0 ≤ α ≤ 1).
    max_alpha, min_alpha : float
        Hard limits for the per‑cell α.

    Returns
    -------
    np.ndarray, shape (n_cells,)
        Per‑cell α values.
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


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = -1.0,
    alpha: float = 0.2,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    robust_scale: bool = True,
    center: bool = True,
    vst: str = "sqrt",
    vst_eps: float = 3.0 / 8.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    a number of practical refinements:

    1️⃣  Library‑size normalisation **to the median library size** (reverse‑norm).
    2️⃣  Variance‑stabilising transform (Anscombe √ or log1p).
    3️⃣  Robust per‑gene centring & scaling (MAD by default).
    4️⃣  Build a k‑NN graph on the scaled data (graphtools).
    5️⃣  Diffuse the data ``t`` steps.
    6️⃣  Undo scaling → back to VST space.
    7️⃣  Adaptive per‑cell blending of raw‑VST and diffused‑VST.
    8️⃣  Inverse VST → back to median‑normalised counts.
    9️⃣  Rescale to the original library sizes.
    🔟  Adaptive shrinkage of very small positive values.

    The defaults are tuned for the PBMC benchmark: modest smoothing
    (``t=2``, ``alpha=0.2``) together with dropout‑aware per‑cell blending
    gives a lower MSE while keeping the Poisson‑loss constraint satisfied.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Passed directly to :class:`graphtools.Graph`.

    beta_shrink : float, default ``-1.0`` (adaptive)
        If < 0 the 5‑th percentile of the positive output is used automatically.
        Larger positive values increase compression of tiny entries.

    alpha : float, default ``0.2``
        Global baseline blending weight (0 → no diffusion, 1 → full diffusion).
        Ignored when ``dropout_alpha=False``.

    dropout_alpha : bool, default ``True``
        Compute per‑cell α from dropout fractions.

    max_alpha, min_alpha : float, default ``0.9`` / ``0.0``
        Hard limits for the adaptive per‑cell α.

    robust_scale : bool, default ``True``
        Use MAD‑based scaling (more robust) instead of classical
        standard‑deviation scaling.

    center : bool, default ``True``
        Subtract the per‑gene centre (median by default) before scaling.

    vst : {"sqrt", "log"}, default ``"sqrt"``
        Variance‑stabilising transform.  ``"sqrt"`` implements the classic
        Anscombe transform ``√(x+ε)``; ``"log"`` applies ``log1p``.

    vst_eps : float, default ``3/8``
        Additive constant for the Anscombe transform (ignored for ``log``).

    verbose : bool, default ``False``
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert input to a dense float matrix (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Reverse‑normalise to the median library size
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1)                # original library sizes
    nonzero_lib = libsize[libsize > 0]
    if nonzero_lib.size == 0:
        median_lib = 1.0
    else:
        median_lib = np.median(nonzero_lib)

    # scaling factor = median / current (=> each cell will sum to median)
    scale_factors = np.ones_like(libsize, dtype=np.float64)
    good_cells = libsize > 0
    scale_factors[good_cells] = median_lib / libsize[good_cells]
    X_norm = X_arr * scale_factors[:, None]    # shape (cells, genes)

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (VST)
    # --------------------------------------------------------------
    if vst == "sqrt":
        eps_vst = float(vst_eps)
        X_vst = np.sqrt(X_norm + eps_vst)
    elif vst == "log":
        # log1p is its own inverse via expm1
        X_vst = np.log1p(X_norm)
        eps_vst = None
    else:
        raise ValueError(f"Unsupported vst '{vst}'. Choose 'sqrt' or 'log'.")

    # --------------------------------------------------------------
    # 3️⃣  Per‑gene robust scaling (centre + MAD / std)
    # --------------------------------------------------------------
    if robust_scale:
        if center:
            X_scaled, gene_scale, gene_center = _scale_center_features_mad(X_vst)
        else:
            # No centering – only MAD scaling around zero
            mad = np.median(np.abs(X_vst), axis=0)
            gene_scale = mad * 1.4826
            gene_scale[gene_scale < 1e-12] = 1.0
            gene_center = np.zeros(n_genes, dtype=np.float64)
            X_scaled = X_vst / gene_scale
        if verbose:
            print("[magic_denoise] robust (MAD) scaling applied")
    else:
        if center:
            X_scaled, gene_scale, gene_center = _scale_center_features_std(X_vst)
        else:
            std = np.std(X_vst, axis=0)
            gene_scale = np.where(std > 1e-12, std, 1.0)
            gene_center = np.zeros(n_genes, dtype=np.float64)
            X_scaled = X_vst / gene_scale
        if verbose:
            print("[magic_denoise] standard‑deviation scaling applied")

    # --------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph (graphtools)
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
    diff_op = graph.diff_op                       # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 5️⃣  Choose matrix for diffusion (approximate Nyström = fast)
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                       # low‑dim approximation
    else:
        data = X_scaled

    # --------------------------------------------------------------
    # 6️⃣  Diffuse for ``t`` steps
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # --------------------------------------------------------------
    # 7️⃣  Inverse transform back to gene space if we used the approximation
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 8️⃣  Undo per‑gene scaling → back to VST space
    # --------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale + gene_center

    # --------------------------------------------------------------
    # 9️⃣  Per‑cell adaptive blending in VST space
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
            print(f"[magic_denoise] scalar blending (α={cell_alpha:.3f})")

    # --------------------------------------------------------------
    # 🔟  Inverse VST → back to counts that sum to the **median** library size
    # --------------------------------------------------------------
    if vst == "sqrt":
        # y = √(x + eps)  →  x = y² - eps
        den_norm = blended_vst * blended_vst - vst_eps
    else:  # log
        den_norm = np.expm1(blended_vst)

    # Numerical safety – tiny negativities can appear because of rounding.
    np.maximum(den_norm, 0.0, out=den_norm)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Rescale to the **original** library sizes
    # --------------------------------------------------------------
    # factor_back = original / median   (handle zeros separately)
    factor_back = np.ones_like(libsize, dtype=np.float64)
    factor_back[good_cells] = libsize[good_cells] / median_lib
    denoised = den_norm * factor_back[:, None]

    # Cells that were completely empty should stay empty.
    denoised[~good_cells, :] = 0.0

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Adaptive shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink < 0:
        # 5‑th percentile of the positive output – fully data‑driven.
        pos_vals = denoised[denoised > 0]
        if pos_vals.size == 0:
            beta = 0.0
        else:
            beta = np.quantile(pos_vals, 0.05)
        if verbose:
            print(f"[magic_denoise] adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print(f"[magic_denoise] applying shrinkage (β={beta:.5g})")
        denoised = _shrink_small_values(denoised, beta)

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Return dense array with the same shape as the input
    # --------------------------------------------------------------
    return denoised
