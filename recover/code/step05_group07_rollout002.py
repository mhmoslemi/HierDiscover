# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
from typing import Tuple, Optional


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
    zero_frac = np.mean(raw_counts == 0, axis=1)          # (n_cells,)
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

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Data matrix that will be diffused.
    diff_op : sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps (t).

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Diffused data matrix.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 3,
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
    robust_scale: bool = False,
    center: bool = False,
    vst_eps: float = 3.0 / 8.0,      # Anscombe constant
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with a strict “reverse‑normalisation” order that preserves the
    Poisson‑loss constraint.

    The pipeline (mirroring the best‑performing MAGIC implementation) is:

    1️⃣  Anscombe VST                               y = √(x + 3⁄8)  
    2️⃣  (optional) robust per‑gene scaling/centering  
    3️⃣  Build a k‑NN graph on the (scaled) VST data  
    4️⃣  Diffuse for ``t`` steps with the row‑stochastic operator  
    5️⃣  Undo scaling + centering → back to VST space  
    6️⃣  Per‑cell (dropout‑aware) blending of raw‑VST and diffused VST  
    7️⃣  **Inverse** Anscombe transform                x̂ = y² – 3⁄8  
    8️⃣  Rescale each cell to its original library size  
    9️⃣  Adaptive shrinkage of tiny positives (β‑shrink)  

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Passed directly to :class:`graphtools.Graph`.

    beta_shrink : float, default 0.08
        Baseline shrinkage strength.  If ``beta_shrink < 0`` the 5‑th
        percentile of the positive output is used automatically.

    alpha : float, default 0.4
        Global baseline blending weight (0 → no diffusion, 1 → full diffusion).
        Ignored when ``dropout_alpha=False``.

    dropout_alpha : bool, default True
        Whether to compute a per‑cell α from dropout fraction.

    max_alpha, min_alpha : float, default 0.9 / 0.0
        Hard limits for the adaptive per‑cell α.

    robust_scale : bool, default False
        If True, scale each gene by its MAD (more robust) after centering.
        If False, no scaling (the original MAGIC pipeline).

    center : bool, default False
        Subtract per‑gene centre (median) before scaling. Ignored when
        ``robust_scale`` is False.

    vst_eps : float, default 3/8
        Additive constant for the Anscombe transform.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative
        and can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣ Anscombe variance‑stabilising transform (sqrt(x + eps))
    # ------------------------------------------------------------------
    X_vst = np.sqrt(X_arr + vst_eps)          # (cells × genes)

    # ------------------------------------------------------------------
    # 2️⃣ Optional per‑gene centering + robust scaling (MAD)
    # ------------------------------------------------------------------
    if robust_scale:
        if center:
            # centre by median, scale by MAD
            gene_center = np.median(X_vst, axis=0)
            X_centered = X_vst - gene_center
        else:
            gene_center = np.zeros(n_genes, dtype=np.float64)
            X_centered = X_vst
        mad = np.median(np.abs(X_centered), axis=0)
        gene_scale = mad * 1.4826                # Gaussian → σ approximation
        gene_scale[gene_scale < 1e-12] = 1.0
        X_scaled = X_centered / gene_scale
        if verbose:
            print("[magic_denoise] Robust (MAD) scaling applied")
    else:
        # No scaling – keep the VST values as‑is.
        X_scaled = X_vst
        gene_scale = np.ones(n_genes, dtype=np.float64)
        gene_center = np.zeros(n_genes, dtype=np.float64)
        if verbose:
            print("[magic_denoise] No per‑gene scaling (baseline MAGIC)")

    # ------------------------------------------------------------------
    # 3️⃣ Build k‑NN graph on the (scaled) VST data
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
    diff_op = graph.diff_op                     # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣ Choose matrix that will be diffused (exact vs approximate)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                     # low‑dim Nystrom representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)  # dense high‑dim matrix

    # ------------------------------------------------------------------
    # 5️⃣ Diffuse for ``t`` steps (MAGIC diffusion)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣ Map back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣ Undo per‑gene scaling/centering → back to VST space
    # ------------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale + gene_center

    # ------------------------------------------------------------------
    # 8️⃣ Per‑cell adaptive blending in VST space
    # ------------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        blended_vst = X_vst + cell_alpha[:, None] * (diffused_vst - X_vst)
        if verbose:
            print("[magic_denoise] Dropout‑aware per‑cell blending applied")
    else:
        cell_alpha = np.clip(alpha, 0.0, 1.0)
        blended_vst = (1.0 - cell_alpha) * X_vst + cell_alpha * diffused_vst
        if verbose:
            print(f"[magic_denoise] Uniform blending (α={cell_alpha:.3f})")

    # ------------------------------------------------------------------
    # 9️⃣ Inverse Anscombe transform (y² – eps) → raw‑count space
    # ------------------------------------------------------------------
    denoised = np.square(blended_vst) - vst_eps
    np.maximum(denoised, 0.0, out=denoised)    # avoid negative artefacts

    # ------------------------------------------------------------------
    # 🔟 Rescale each cell to its original library size (preserve global scale)
    # ------------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)                # (n_cells,)
    # Guard against empty cells (should not happen for PBMC)
    safe_orig = np.where(original_libsize == 0, 1.0, original_libsize)

    denoised_cell_sums = denoised.sum(axis=1)
    safe_cell_sums = np.where(denoised_cell_sums == 0, 1.0, denoised_cell_sums)

    scaling_factors = safe_orig / safe_cell_sums
    denoised = denoised * scaling_factors[:, None]

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Adaptive shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        # Adaptive β: 5‑th percentile of the positive denoised values
        pos_vals = denoised[denoised > 0]
        if pos_vals.size == 0:
            beta = 0.0
        else:
            beta = np.quantile(pos_vals, 0.05)
        if verbose:
            print(f"[magic_denoise] Adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (β={beta:.5g})")
        denoised = _shrink_small_values(denoised, beta)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Return dense array matching input shape.
    # ------------------------------------------------------------------
    return denoised
