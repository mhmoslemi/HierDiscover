# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (reverse‑normalisation)
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
from typing import Tuple, Optional


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    Transformation for each x>0:
        x ↦ x² / (x + β)
    Zero entries stay zero.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative matrix.
    beta : float
        Shrinkage strength (β > 0).

    Returns
    -------
    np.ndarray, same shape as ``X``.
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
    Median‑absolute‑deviation (MAD) scaling with centering.

    Returns the scaled matrix, per‑gene scale (≈ σ) and per‑gene centre
    (median).
    """
    centre = np.median(X, axis=0)
    X_centered = X - centre
    mad = np.median(np.abs(X_centered), axis=0)
    scale = mad * 1.4826  # Approximate σ under Gaussian assumption
    scale[scale < eps] = 1.0
    X_scaled = X_centered / scale
    return X_scaled, scale, centre


def _scale_center_features_std(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Classical mean‑centering + standard‑deviation scaling.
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
    exponent: float = 1.0,
) -> np.ndarray:
    """
    Compute a per‑cell blending weight α based on the fraction of drop‑outs
    (zeros).  Cells with many zeros receive a larger α (more smoothing).

    The raw zero‑fraction is raised to ``exponent`` before being linearly
    rescaled to the range [min_alpha, max_alpha].
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)        # (n_cells,)
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        # Apply a power transform to make the mapping more gradual
        weight = (zero_frac / median_zero) ** exponent
    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def _diffuse_data(data, diff_op: sparse.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` repeatedly (``n_iter`` times).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _gene_total_rescaling(
    denoised: np.ndarray, original_gene_totals: np.ndarray
) -> np.ndarray:
    """
    Rescale columns so that each gene retains its original total count.
    After rescaling we renormalise rows to the original library sizes.
    """
    col_sum = denoised.sum(axis=0)
    scale = np.ones_like(original_gene_totals, dtype=np.float64)
    mask = col_sum > 0
    scale[mask] = original_gene_totals[mask] / col_sum[mask]
    denoised = denoised * scale               # column‑wise scaling
    return denoised


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 5,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.5,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    dropout_alpha_exponent: float = 1.0,
    robust_scale: bool = True,
    center: bool = True,
    vst_eps: float = 3.0 / 8.0,               # Anscombe constant
    subtract_eps: bool = True,
    zero_thresh: float = 1.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with a set of refinements that improve MSE while keeping the Poisson
    loss within the required bound.

    The pipeline mirrors the “reverse‑normalisation” MAGIC described in the
    benchmark, with three extra steps:

    1️⃣  Gene‑wise total‑count rescaling after the inverse VST step.  
    2️⃣  Subtraction of the VST constant (``‑ε``) after squaring.  
    3️⃣  Zero‑thresholding of very small values (default = 1 count).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Passed directly to :class:`graphtools.Graph`.

    beta_shrink : float, default 0.08
        Strength of the “shrink‑small‑values” step.  If < 0 the
        5‑th percentile of the positive output is used automatically.

    alpha : float, default 0.5
        Global baseline blending weight (0 → no diffusion, 1 → full diffusion).
        Ignored when ``dropout_alpha=False``.

    dropout_alpha : bool, default True
        Whether to compute a per‑cell α from dropout fraction.

    max_alpha, min_alpha : float, default 0.9 / 0.0
        Hard limits for the adaptive per‑cell α.

    dropout_alpha_exponent : float, default 1.0
        Power applied to the zero‑fraction before linear scaling.  Values
        > 1 increase the contrast between low‑ and high‑dropout cells.

    robust_scale, center : bool, default True
        Perform MAD‑based scaling and median centering (recommended).

    vst_eps : float, default 3/8
        Additive constant for the Anscombe variance‑stabilising transform.

    subtract_eps : bool, default True
        Apply the exact inverse of the VST (``‑ε`` after squaring).

    zero_thresh : float, default 1.0
        Values below this threshold are set to **exactly** zero after all
        other processing (helps Poisson loss and MSE).

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative
        and can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣ Convert to dense float array
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] input shape :", X_arr.shape)

    n_cells, n_genes = X_arr.shape

    # Preserve totals for later rescaling
    orig_libsize = X_arr.sum(axis=1)                     # (n_cells,)
    original_gene_totals = X_arr.sum(axis=0)             # (n_genes,)

    # --------------------------------------------------------------
    # 1️⃣ Anscombe VST : y = √(x + ε)
    # --------------------------------------------------------------
    X_vst = np.sqrt(X_arr + vst_eps)

    # --------------------------------------------------------------
    # 2️⃣ Per‑gene centering + robust scaling (median / MAD)
    # --------------------------------------------------------------
    if robust_scale:
        if center:
            X_scaled, gene_scale, gene_center = _scale_center_features_mad(
                X_vst
            )
        else:
            # No centering – just MAD scaling around zero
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
            X_scaled, gene_scale, gene_center = _scale_center_features_std(
                X_vst
            )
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
    # 4️⃣ Choose matrix that will be diffused (approx vs exact)
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣ Diffuse for ``t`` steps (repeated multiplication)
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
    # 7️⃣ Undo gene‑wise scaling & centering → back to VST space
    # --------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale + gene_center   # (cells × genes)

    # --------------------------------------------------------------
    # 8️⃣ Adaptive per‑cell blending in VST space
    # --------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
            exponent=dropout_alpha_exponent,
        )
        blended_vst = X_vst + cell_alpha[:, None] * (diffused_vst - X_vst)
        if verbose:
            print("[magic_denoise] per‑cell adaptive blending applied")
    else:
        # scalar blending (classic MAGIC)
        cell_alpha = np.clip(alpha, 0.0, 1.0)
        blended_vst = (1.0 - cell_alpha) * X_vst + cell_alpha * diffused_vst
        if verbose:
            print("[magic_denoise] scalar blending (α={:.3f})".format(cell_alpha))

    # --------------------------------------------------------------
    # 9️⃣ Library‑size normalisation **in VST space**
    # --------------------------------------------------------------
    # After this step each row sums to 1.0 (i.e. a probability vector).
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=True
    )
    # blended_norm now has row‑sum = 1

    # --------------------------------------------------------------
    # 🔟 Inverse VST (square) and bring back original library sizes
    # --------------------------------------------------------------
    denoised = np.square(blended_norm) * orig_libsize[:, None]

    # Exact inverse of the Anscombe transform (subtract ε) – only if requested
    if subtract_eps:
        denoised = np.maximum(denoised - vst_eps, 0.0)

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Gene‑total rescaling (preserve original per‑gene sums)
    # --------------------------------------------------------------
    denoised = _gene_total_rescaling(denoised, original_gene_totals)

    # After column‑wise scaling the row‑sums have drifted; renormalise
    row_sum = denoised.sum(axis=1)
    # Protect against division by zero (unlikely after previous steps)
    safe_row_sum = np.where(row_sum == 0, 1.0, row_sum)
    denoised = denoised * (orig_libsize / safe_row_sum)[:, None]

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Adaptive shrinkage of tiny positives
    # --------------------------------------------------------------
    if beta_shrink < 0:
        # Adaptive β = 5‑th percentile of the positive values
        pos_vals = denoised[denoised > 0]
        beta = float(np.quantile(pos_vals, 0.05)) if pos_vals.size else 0.0
        if verbose:
            print(
                "[magic_denoise] adaptive β‑shrinkage (β={:.5g})".format(beta)
            )
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print("[magic_denoise] applying shrinkage (β={:.5g})".format(beta))
        denoised = _shrink_small_values(denoised, beta)

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Zero‑thresholding (push very small values to exact 0)
    # --------------------------------------------------------------
    if zero_thresh > 0:
        if verbose:
            print(
                "[magic_denoise] zero‑thresholding (threshold={})".format(
                    zero_thresh
                )
            )
        denoised[denoised < zero_thresh] = 0.0

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Final safety – ensure non‑negative, correct shape
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)
    return denoised
