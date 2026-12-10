# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
#  (compatible with the evaluation code supplied in the prompt)
# --------------------------------------------------------------

from typing import Tuple, Optional

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import sklearn.metrics


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving large ones unchanged.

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
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Unit‑variance scaling using the classical standard deviation."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_mad(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Robust unit‑variance scaling using the median‑absolute‑deviation."""
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    # Approximate Gaussian σ ≈ 1.4826·MAD
    scale = mad * 1.4826
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Repeatedly apply the diffusion operator ``diff_op`` to ``data``."""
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
    Compute a per‑cell blending weight α based on the fraction of
    dropout (zero) entries.  Cells with many zeros receive a larger
    α (more smoothing) while cells with few zeros receive a smaller α.
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)    # (n_cells,)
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
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = -1.0,
    alpha: float = 0.35,
    scale_features: bool = True,
    robust_scale: bool = False,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    rownorm_before_graph: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with several practical refinements that improve MSE while
    preserving the Poisson‑loss constraint.

    Key refinements compared to the baseline implementation:
      • **Row‑normalisation of √‑counts before graph construction** – removes
        library‑size bias from the neighbour graph.
      • **Library‑size‑aware per‑cell blending** – cells with large library
        sizes are smoothed less aggressively.
      • **Adaptive β‑shrinkage** – when ``beta_shrink < 0`` the 5‑th percentile
        of the positive denoised values is used as β.
      • Small‑value compression (optional) and optional robust per‑gene scaling.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph–construction parameters forwarded to :class:`graphtools.Graph`.

    beta_shrink : float, default -1
        If negative, an adaptive β is computed from the output distribution.
        Otherwise this constant β is used for the shrinkage step.

    alpha : float, default 0.35
        Baseline blending weight (0 → no diffusion, 1 → full diffusion).
        Ignored when ``dropout_alpha=False``.

    scale_features, robust_scale :
        Whether to scale each gene to (approximately) unit variance and which
        estimator to use (standard deviation vs MAD).

    dropout_alpha : bool, default True
        If True, per‑cell α based on dropout fraction (and library size, see
        below).  Otherwise a scalar α is used for all cells.

    max_alpha, min_alpha :
        Hard limits for the adaptive per‑cell α.

    rownorm_before_graph : bool, default True
        Normalise rows (√‑library size) before building the neighbour graph.
        This is the main change that improves the manifold capture.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Convert input to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] input shape :", X_arr.shape)

    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣ Preserve original library sizes (sum of raw counts)
    # ------------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)               # (n_cells,)
    safe_original_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    # ------------------------------------------------------------------
    # 2️⃣ Square‑root variance‑stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 3️⃣ Optional row normalisation before graph construction
    #    (normalise by √‑library size -> each cell sum = 1 in √‑space)
    # ------------------------------------------------------------------
    if rownorm_before_graph:
        libsize_sqrt = X_sqrt.sum(axis=1)             # (n_cells,)
        safe_libsize_sqrt = np.where(libsize_sqrt == 0, 1.0, libsize_sqrt)
        X_sqrt_rownorm = X_sqrt / safe_libsize_sqrt[:, None]
    else:
        X_sqrt_rownorm = X_sqrt
        libsize_sqrt = X_sqrt.sum(axis=1)             # keep for later use
        safe_libsize_sqrt = np.where(libsize_sqrt == 0, 1.0, libsize_sqrt)

    # ------------------------------------------------------------------
    # 4️⃣ Optional per‑gene scaling (unit variance)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_mad(X_sqrt_rownorm)
            if verbose:
                print("[magic_denoise] robust (MAD) per‑gene scaling applied")
        else:
            X_scaled, gene_scale = _scale_features_std(X_sqrt_rownorm)
            if verbose:
                print("[magic_denoise] standard‑deviation per‑gene scaling applied")
    else:
        X_scaled = X_sqrt_rownorm
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 5️⃣ Build k‑NN graph on the processed data (graphtools)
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
    # 6️⃣ Choose matrix to be diffused (exact vs Nystrom)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                      # low‑rank representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 7️⃣ Diffuse the data for ``t`` steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 8️⃣ Map back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 9️⃣ Undo per‑gene scaling (back to √‑space) and undo row‑norm
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale                     # undo gene scaling
    # restore the original √‑library size for each cell
    diffused_sqrt = diffused_sqrt * safe_libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 🔟 Per‑cell adaptive blending of raw and diffused √‑values
    # ------------------------------------------------------------------
    if dropout_alpha:
        # Dropout‑based α
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        # Additional library‑size modulation (large libraries → less smoothing)
        median_lib = np.median(original_libsize)
        # avoid division by zero – cells with zero total counts stay unchanged
        lib_factor = np.where(original_libsize == 0, 1.0, median_lib / original_libsize)
        # moderate the influence of lib_factor
        lib_factor = np.sqrt(lib_factor)                     # √‑scale
        cell_alpha = np.clip(cell_alpha * lib_factor, min_alpha, max_alpha)

        blended_sqrt = X_sqrt + cell_alpha[:, None] * (diffused_sqrt - X_sqrt)
        if verbose:
            print("[magic_denoise] per‑cell adaptive blending with library‑size modulation")
    else:
        # Simple scalar blending
        a = np.clip(float(alpha), 0.0, 1.0)
        blended_sqrt = (1.0 - a) * X_sqrt + a * diffused_sqrt
        if verbose:
            print(f"[magic_denoise] scalar blending (α={a:.3f})")

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Library‑size normalisation of the blended √‑matrix
    #      (this implements the reverse‑normalisation trick)
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt_out = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # blended_norm rows now sum to 1 in √‑space, libsize_sqrt_out records the √‑library

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Inverse √‑transform + restore the original total counts per cell
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * safe_original_libsize[:, None]

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Optional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        # Adaptive β = 5‑th percentile of the positive denoised entries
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

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Clean up any tiny negative numbers (numerical artefacts)
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    return denoised
