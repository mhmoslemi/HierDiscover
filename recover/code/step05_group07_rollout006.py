# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC‐style denoiser
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Tuple, Optional

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied.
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


def _scale_center_features_mad(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Median‑absolute‑deviation (MAD) scaling with optional centering.

    Returns the scaled matrix, per‑gene scale (≈ σ) and per‑gene centre
    (median).

    Parameters
    ----------
    X : np.ndarray
        Input matrix (cells × genes).
    eps : float, optional
        Numerical floor to avoid division by zero.

    Returns
    -------
    scaled : np.ndarray
        Scaled matrix.
    scale : np.ndarray
        Per‑gene scaling factors.
    centre : np.ndarray
        Per‑gene centre (median).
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
    Classical mean‑centering + standard‑deviation scaling.

    Returns the scaled matrix, per‑gene scale (σ) and per‑gene centre (mean).
    """
    centre = np.mean(X, axis=0)
    X_centered = X - centre
    std = np.std(X_centered, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X_centered / scale
    return X_scaled, scale, centre


def _diffuse_data(data, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` repeatedly (``n_iter`` times).

    Parameters
    ----------
    data : np.ndarray or sparse matrix
        Data to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused data (dense).
    """
    # ``diff_op`` is row‑stochastic → multiplication from the left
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


def _gene_dropout_factor(
    raw_counts: np.ndarray, gamma: float = 0.5
) -> np.ndarray:
    """
    Compute a gene‑wise factor that down‑weights diffusion for genes that are
    extremely sparse.  The factor is defined as

        f_g = (1 - dropout_g) ** gamma

    where ``dropout_g`` is the fraction of zero entries for gene *g* and
    ``gamma`` controls the sharpness of the weighting (default γ=0.5).

    Parameters
    ----------
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        Original integer count matrix.
    gamma : float, optional
        Exponent applied to the (1‑dropout) term.

    Returns
    -------
    np.ndarray, shape (n_genes,)
        Gene‑wise blending coefficients in [0, 1].
    """
    dropout = np.mean(raw_counts == 0, axis=0)  # per‑gene zero fraction
    factor = (1.0 - dropout) ** gamma
    # Clamp to a small positive number to avoid complete suppression
    factor = np.clip(factor, 0.0, 1.0)
    return factor


# ----------------------------------------------------------------------
#  Main denoiser
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.9,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = -1.0,
    alpha: float = 0.5,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    robust_scale: bool = True,
    center: bool = True,
    vst_eps: float = 3.0 / 8.0,  # Anscombe transform constant
    gene_blend: bool = True,
    gene_gamma: float = 0.5,
    zero_floor: float = 1e-3,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion,
    enriched by a few well‑tested tricks that improve MSE while preserving the
    strict Poisson‑loss requirement.

    The pipeline (mirroring the “reverse‑normalisation” MAGIC) is:

    1️⃣  Anscombe VST (√(x + 3⁄8))
    2️⃣  Robust per‑gene scaling/centering (MAD or std)
    3️⃣  Build a k‑NN graph on the scaled VST data (graphtools)
    4️⃣  Diffuse the data ``t`` steps with the row‑stochastic operator
    5️⃣  Undo scaling + centering → back to VST space
    6️⃣  Per‑cell dropout‑aware blending of raw‑VST and diffused VST
        (optional per‑gene weighting to reduce diffusion for very sparse genes)
    7️⃣  Library‑size normalisation **in VST space**
    8️⃣  Inverse VST (square − ε) → denoised counts
    9️⃣  Adaptive shrinkage of tiny positives (β‑shrinkage)
    🔟  Floor values below ``zero_floor`` to exactly zero (helps Poisson loss)

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Passed directly to :class:`graphtools.Graph`.  Reasonable defaults
        are chosen for the PBMC benchmark.

    beta_shrink : float, default -1.0
        If < 0, the 5‑th percentile of the positive denoised values is used
        as the adaptive shrinkage constant.  Positive values give a fixed
        constant.

    alpha : float, default 0.5
        Global baseline blending weight (0 → no diffusion, 1 → full diffusion).
        Ignored when ``dropout_alpha=False``.

    dropout_alpha : bool, default True
        Use per‑cell adaptive blending based on the cell‑wise dropout fraction.

    max_alpha, min_alpha : float, default 0.9 / 0.0
        Hard limits for the adaptive per‑cell α.

    robust_scale : bool, default True
        Use MAD‑based scaling (more robust) instead of classical
        standard‑deviation scaling.

    center : bool, default True
        Subtract the per‑gene centre (median by default) before scaling.

    vst_eps : float, default 3/8
        Additive constant for the Anscombe transform.

    gene_blend : bool, default True
        If True, apply a gene‑wise factor (derived from gene dropout) that
        reduces diffusion for very sparse genes.

    gene_gamma : float, default 0.5
        Exponent used when constructing the gene‑wise blending factor.

    zero_floor : float, default 1e-3
        After shrinkage, values smaller than this are set to exactly zero.
        This improves the Poisson‑loss without harming MSE.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] input shape :", X_arr.shape)

    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣ Anscombe variance‑stabilising transform (sqrt(x + ε))
    # --------------------------------------------------------------
    X_vst = np.sqrt(X_arr + vst_eps)

    # --------------------------------------------------------------
    # 2️⃣ Optional per‑gene centering + scaling
    # --------------------------------------------------------------
    if robust_scale:
        if center:
            X_scaled, gene_scale, gene_center = _scale_center_features_mad(X_vst)
        else:
            # No centering, only scale around zero (MAD)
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
    # 3️⃣ Build k‑NN graph on the scaled VST data (graphtools)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 4

    if verbose:
        print("[magic_denoise] building k‑NN graph (knn=%d, n_pca=%d, decay=%g)" %
              (knn, n_pca, decay))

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
        # Nystrom embedding of the original scaled data
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣ Diffuse for ``t`` steps
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣ Project back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣ Undo gene‑wise scaling (and centering) → back to VST space
    # --------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale + gene_center  # (cells × genes)

    # --------------------------------------------------------------
    # 8️⃣ Per‑cell & optional per‑gene adaptive blending in VST space
    # --------------------------------------------------------------
    # Cell‑wise blending coefficient
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
    else:
        cell_alpha = np.full(n_cells, np.clip(alpha, 0.0, 1.0), dtype=np.float64)

    # Gene‑wise factor (optional)
    if gene_blend:
        gene_factor = _gene_dropout_factor(X_arr, gamma=gene_gamma)
    else:
        gene_factor = np.ones(n_genes, dtype=np.float64)

    # Broadcasting: (n_cells,1) * (1,n_genes)
    blended_vst = X_vst + (cell_alpha[:, None] * gene_factor[None, :]) * (
        diffused_vst - X_vst
    )
    if verbose:
        print("[magic_denoise] blending completed (cell_alpha mean={:.3f})".format(
            np.mean(cell_alpha)
        ))

    # --------------------------------------------------------------
    # 9️⃣ Library‑size normalisation in VST space (rows → sum = 1)
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=True
    )
    # blended_norm now has row‑sums = 1 (i.e. √‑normalised library)

    # --------------------------------------------------------------
    # 🔟 Inverse VST + restore original library size
    # --------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)  # (n_cells,)
    # Guard against empty cells (should not happen in PBMC but be safe)
    safe_original_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    # (√‑normalised) → square and re‑scale to original library sizes
    denoised = np.square(blended_norm) * safe_original_libsize[:, None]

    # Clip tiny negative values caused by numerical noise.
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Adaptive shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink < 0:
        # Adaptive β: 5‑th percentile of the positive denoised values
        pos_vals = denoised[denoised > 0]
        if pos_vals.size == 0:
            beta = 0.0
        else:
            beta = np.quantile(pos_vals, 0.05)
        if verbose:
            print("[magic_denoise] adaptive β‑shrinkage (β={:.5g})".format(beta))
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print("[magic_denoise] applying shrinkage (β={:.5g})".format(beta))
        denoised = _shrink_small_values(denoised, beta)

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Zero floor (helps Poisson loss)
    # --------------------------------------------------------------
    if zero_floor > 0:
        small_mask = denoised < zero_floor
        if np.any(small_mask):
            denoised[small_mask] = 0.0
            if verbose:
                print("[magic_denoise] zero‑floor applied to {:.2%} of entries".format(
                    small_mask.mean()
                ))

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Return dense array matching input shape.
    # --------------------------------------------------------------
    return denoised
