# --------------------------------------------------------------
#  Improved Adaptive‑Depth MAGIC Denoiser
# --------------------------------------------------------------
#  The function `magic_denoise` follows the specification:
#  - Input  : raw integer counts (dense or sparse, shape (n_cells, n_genes))
#  - Output : denoised float matrix of the same shape
#  - All helper functions are top‑level (no closures)
# --------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import sklearn.metrics
from typing import Tuple, Optional

# ------------------------------------------------------------------
# Helper 1 –  variance stabilising transform (VST) and its inverse
# ------------------------------------------------------------------
def _vst_transform(X: np.ndarray, method: str = "anscombe") -> np.ndarray:
    """
    Apply a variance‑stabilising transform to raw counts.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative integer counts.
    method : {"sqrt", "anscombe"}
        Transformation to use.
        * "sqrt"      – y = √x
        * "anscombe" – y = 2·√(x + 3/8)  (default, better Gaussian approximation)

    Returns
    -------
    np.ndarray, same shape as X, dtype float64
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    if method == "sqrt":
        return np.sqrt(X)
    elif method == "anscombe":
        return 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        raise ValueError(f"Unsupported VST method: {method!r}")


def _inverse_vst(Y: np.ndarray, method: str = "anscombe") -> np.ndarray:
    """
    Approximate inverse of the VST used in ``_vst_transform``.

    Parameters
    ----------
    Y : np.ndarray
        Result of ``_vst_transform``.
    method : {"sqrt", "anscombe"}
        Same method that was used for the forward transform.

    Returns
    -------
    np.ndarray, same shape as Y, containing estimated raw counts.
    """
    if method == "sqrt":
        return np.square(Y)
    elif method == "anscombe":
        # Inverse of y = 2*sqrt(x + 3/8)  =>  x = (y/2)^2 - 3/8
        X = (Y / 2.0) ** 2 - 3.0 / 8.0
        # Small negative values can appear because the transform is only an
        # approximation; clip them to zero.
        np.maximum(X, 0.0, out=X)
        return X
    else:
        raise ValueError(f"Unsupported VST method: {method!r}")


# ------------------------------------------------------------------
# Helper 2 –  scaling (standard‑dev or MAD) with optional dropout weighting
# ------------------------------------------------------------------
def _scale_features_std(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray]:
    """Classical standard‑deviation scaling (unit‑variance)."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_mad(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray]:
    """MAD‑based scaling (robust unit‑variance)."""
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    scale = mad * 1.4826  # Gaussian conversion factor
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _gene_dropout_weights(
    X_raw: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """
    Compute per‑gene dropout‑based weights.

    Genes that are observed in few cells (high zero‑fraction) receive a
    smaller weight when the graph is constructed.  The weights are
    normalised so that their median equals 1.0.

    Returns
    -------
    np.ndarray, shape (n_genes,)
    """
    # fraction of zeros per gene
    zero_frac = np.mean(X_raw == 0, axis=0)  # (n_genes,)
    # Simple weight: 1 – zero_frac  (higher weight → low dropout)
    w = 1.0 - zero_frac
    w = np.maximum(w, eps)  # avoid exact zeros
    # Normalise median to 1.0 (so most genes stay unchanged)
    median_w = np.median(w)
    if median_w > 0:
        w /= median_w
    else:
        w[:] = 1.0
    return w


# ------------------------------------------------------------------
# Helper 3 –  per‑cell blending & depth weights (logistic version)
# ------------------------------------------------------------------
def _logistic_weight(
    zero_frac: np.ndarray,
    median_zero: float,
    steepness: float = 10.0,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
) -> np.ndarray:
    """
    Logistic mapping of dropout fraction to the interval [clip_min, clip_max].

    The logistic function yields a smooth transition around the median drop‑out.
    """
    # centred around the median, scaled by steepness
    z = (zero_frac - median_zero) * steepness
    w = 1.0 / (1.0 + np.exp(-z))
    # Stretch to the desired interval
    w = clip_min + (clip_max - clip_min) * w
    return w


def _cell_alpha_dropout(
    X_raw: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    steepness: float = 10.0,
) -> np.ndarray:
    """
    Per‑cell blending weight α based on dropout fraction, using a logistic
    mapping.  Cells with many zeros receive a larger α (more smoothing).
    """
    zero_frac = np.mean(X_raw == 0, axis=1)  # (n_cells,)
    median_zero = np.median(zero_frac)
    w = _logistic_weight(
        zero_frac, median_zero, steepness=steepness, clip_min=0.0, clip_max=1.0
    )
    cell_alpha = base_alpha * w
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def _depth_mix_weight(
    X_raw: np.ndarray,
    steepness: float = 10.0,
) -> np.ndarray:
    """
    Per‑cell weight that controls the mixing of the short‑ and long‑diffusion
    results.  High‑dropout cells get a larger weight for the long diffusion.
    """
    zero_frac = np.mean(X_raw == 0, axis=1)
    median_zero = np.median(zero_frac)
    max_zero = np.max(zero_frac)
    # Linear version from the original code was:
    #   (zero_frac - median) / (max - median)
    # Here we use a logistic version for smoother behaviour.
    w = _logistic_weight(
        zero_frac,
        median_zero,
        steepness=steepness,
        clip_min=0.0,
        clip_max=1.0,
    )
    return w


# ------------------------------------------------------------------
# Helper 4 –  diffusion in the (low‑dim) graph space
# ------------------------------------------------------------------
def _diffuse_data(
    data: np.ndarray,
    diff_op: sp.spmatrix,
    n_iter: int,
) -> np.ndarray:
    """Repeatedly apply diffusion operator ``diff_op`` to ``data``."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


# ------------------------------------------------------------------
# Main function –  improved MAGIC denoiser
# ------------------------------------------------------------------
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
    scale_features: bool = True,
    robust_scale: bool = False,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    vst_method: str = "anscombe",
    dropout_weight_steepness: float = 10.0,
    alpha_steepness: float = 10.0,
    depth_weight_steepness: float = 10.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts with an adaptive‑depth MAGIC diffusion.

    The implementation adds:
    * **Anscombe VST** (default) – superior variance stabilisation.
    * **Gene‑wise dropout weighting** – down‑weights rarely‑observed genes when
      the neighbor graph is built (weights are undone after the inverse transform).
    * **Logistic per‑cell weighting** for both depth mixing and blending α,
      providing smoother transitions for high‑dropout cells.
    * All steps respect the “reverse‑normalisation’’ order required for the
      Poisson constraint used in the benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Passed directly to :class:`graphtools.Graph`.
    beta_shrink : float, default 0.08
        Shrinkage strength for very small positive values (β>0).  Set
        ``beta_shrink<0`` to compute β as the 5‑th percentile of positive values.
    alpha : float, default 0.4
        Baseline blending weight for raw vs. diffused signal (before per‑cell
        adaptation).
    scale_features : bool, default True
        Whether to scale each gene to (approximately) unit variance.
    robust_scale : bool, default False
        If True, use MAD‑based scaling instead of standard‑deviation scaling.
    dropout_alpha : bool, default True
        Compute per‑cell blending α based on dropout fraction.
    max_alpha, min_alpha : float, default 0.9 / 0.0
        Limits for adaptive per‑cell α.
    vst_method : {"sqrt", "anscombe"}, default "anscombe"
        Variance‑stabilising transform applied before diffusion.
    dropout_weight_steepness, alpha_steepness, depth_weight_steepness :
        Controls the steepness of the logistic mappings (larger → sharper transition).
    verbose : bool, default False
        Print progress information.
    kwargs :
        Additional arguments are ignored (kept for compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣ Load data as dense float array (no copy if already dense)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Data shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (VST)
    # --------------------------------------------------------------
    X_vst = _vst_transform(X_arr, method=vst_method)
    if verbose:
        print(f"[magic_denoise] Applied VST ({vst_method})")

    # --------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance)
    # --------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled_base, gene_scale = _scale_features_mad(X_vst)
            if verbose:
                print("[magic_denoise] Robust (MAD) scaling applied")
        else:
            X_scaled_base, gene_scale = _scale_features_std(X_vst)
            if verbose:
                print("[magic_denoise] Standard‑deviation scaling applied")
    else:
        X_scaled_base = X_vst
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣  Drop‑out weighting of genes (folded into scaling)
    # --------------------------------------------------------------
    gene_dropout_w = _gene_dropout_weights(X_arr)
    # combine the two scalings: first multiply by dropout weight, then divide by
    # the variance‑scaling factor.
    X_scaled = X_scaled_base * gene_dropout_w / gene_scale
    # Store the combined factor needed for the inverse step later:
    #   X_vst ≈ X_scaled * gene_scale / gene_dropout_w
    inv_gene_factor = gene_scale / gene_dropout_w

    # --------------------------------------------------------------
    # 4️⃣  Build k‑NN graph on the weighted, scaled VST matrix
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
    # 5️⃣  Choose low‑dimensional representation for diffusion
    # --------------------------------------------------------------
    if solver == "approximate":
        base_data = graph.data_nu  # low‑dim Nystrom embedding
    else:
        base_data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 6️⃣  Two diffusion depths (short & long)
    # --------------------------------------------------------------
    t_small = max(1, int(np.floor(t * 0.5)))
    t_large = max(1, int(np.ceil(t * 1.5)))
    if t_large == t_small:
        t_large = t_small + 1
    if verbose:
        print(f"[magic_denoise] Diffusion steps – small:{t_small}, large:{t_large}")

    # --------------------------------------------------------------
    # 7️⃣  Diffuse at both depths (operates on low‑dim embedding)
    # --------------------------------------------------------------
    data_small = _diffuse_data(base_data.copy(), diff_op, t_small)
    data_large = _diffuse_data(base_data.copy(), diff_op, t_large)

    # --------------------------------------------------------------
    # 8️⃣  Per‑cell depth mixing weight (logistic)
    # --------------------------------------------------------------
    depth_weight = _depth_mix_weight(
        X_arr, steepness=depth_weight_steepness
    )  # (n_cells,)
    depth_weight_col = depth_weight[:, None]  # broadcast

    # --------------------------------------------------------------
    # 9️⃣  Combine the two diffusions **in the low‑dim space**
    # --------------------------------------------------------------
    data_comb = (1.0 - depth_weight_col) * data_small + depth_weight_col * data_large

    # --------------------------------------------------------------
    # 1️⃣0️⃣ Map back to full gene space
    # --------------------------------------------------------------
    if solver == "approximate":
        diff_scaled = graph.inverse_transform(data_comb, columns=None)
    else:
        diff_scaled = data_comb
    diff_scaled = scprep.utils.toarray(diff_scaled)  # dense (n_cells, n_genes)

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Undo scaling & dropout weighting → back to VST space
    # --------------------------------------------------------------
    diff_vst = diff_scaled * inv_gene_factor  # broadcasting over genes

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Linear (or per‑cell) blending of raw and diffused VST values
    # --------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_alpha_dropout(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
            steepness=alpha_steepness,
        )
        blended_vst = X_vst + cell_alpha[:, None] * (diff_vst - X_vst)
        if verbose:
            print("[magic_denoise] Adaptive per‑cell blending applied")
    else:
        alpha_clipped = np.clip(float(alpha), 0.0, 1.0)
        blended_vst = (1.0 - alpha_clipped) * X_vst + alpha_clipped * diff_vst
        if verbose:
            print(f"[magic_denoise] Scalar blending (α={alpha_clipped:.3f})")

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Library‑size normalise the blended VST matrix (rows → sum = 1)
    # --------------------------------------------------------------
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Inverse VST + restore original library size
    # --------------------------------------------------------------
    # Convert back to estimated raw counts (still fractional)
    inv_counts = _inverse_vst(blended_norm, method=vst_method)
    # Restore per‑cell library size (total counts before denoising)
    original_libsize = X_arr.sum(axis=1)  # (n_cells,)
    safe_libsize = np.where(original_libsize == 0, 1.0, original_libsize)
    denoised = inv_counts * safe_libsize[:, None]

    # --------------------------------------------------------------
    # 1️⃣5️⃣ Clip tiny negatives (numerical drift) to zero
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣6️⃣ Shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink < 0:
        pos_vals = denoised[denoised > 0]
        beta = float(np.quantile(pos_vals, 0.05)) if pos_vals.size else 0.0
        if verbose:
            print(f"[magic_denoise] Adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (β={beta:.5g})")
        # _shrink_small_values defined in the original code (kept unchanged)
        denoised = _shrink_small_values(denoised, beta)

    # --------------------------------------------------------------
    # 1️⃣7️⃣ Return denoised matrix (same shape as input)
    # --------------------------------------------------------------
    return denoised


# ------------------------------------------------------------------
# Helper 17 –  small‑value shrinkage (unchanged from baseline)
# ------------------------------------------------------------------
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
