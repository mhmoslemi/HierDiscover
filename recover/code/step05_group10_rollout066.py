# --------------------------------------------------------------
#  Improved MAGIC‑style denoising (reverse‑normalisation order)
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Tuple


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x>0:   x ↦ x²/(x+β)
    Zero entries stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Classic z‑score: divide by the (non‑zero) standard deviation."""
    std = np.std(X, axis=0)
    scale = np.where(std > eps, std, 1.0)
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_mad(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Robust scaling with the median‑absolute‑deviation (MAD)."""
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    scale = mad * 1.4826                # conversion factor for Gaussian data
    scale = np.where(scale > eps, scale, 1.0)
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Repeatedly apply the diffusion operator `diff_op` to `data`."""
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
    Per‑cell blending weight α based on the cell‑wise zero‑fraction.
    Cells with many zeros get a larger α (more smoothing).
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)                # (n_cells,)
    min_z = zero_frac.min()
    max_z = zero_frac.max()
    if max_z - min_z > 0:
        weight = (zero_frac - min_z) / (max_z - min_z)          # linear min‑max scaling
    else:
        weight = np.zeros_like(zero_frac)
    alpha = base_alpha * weight
    return np.clip(alpha, min_alpha, max_alpha)


def _gene_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """
    Per‑gene blending weight α based on the gene‑wise zero‑fraction.
    Highly‑dropout genes are smoothed more strongly.
    """
    zero_frac = np.mean(raw_counts == 0, axis=0)                # (n_genes,)
    min_z = zero_frac.min()
    max_z = zero_frac.max()
    if max_z - min_z > 0:
        weight = (zero_frac - min_z) / (max_z - min_z)
    else:
        weight = np.zeros_like(zero_frac)
    alpha = base_alpha * weight
    return np.clip(alpha, min_alpha, max_alpha)


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 6,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.4,
    min_alpha: float = 0.0,
    max_alpha: float = 0.9,
    scale_features: bool = True,
    robust_scale: bool = True,
    dropout_alpha: bool = True,
    gene_dropout_alpha: bool = True,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an adaptive‑depth
    MAGIC‑style diffusion.  The routine follows the “reverse‑normalisation”
    order required for the Poisson constraint and introduces gene‑wise
    adaptive smoothing together with a more continuous weighting of the
    diffusion depth.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Passed directly to :class:`graphtools.Graph`.

    beta_shrink : float, default 0.08
        Strength of the small‑value shrinkage.  ``beta_shrink < 0`` triggers
        an adaptive 5‑th‑percentile estimate.

    alpha, min_alpha, max_alpha : float
        Baseline blending weight and hard limits for the per‑cell / per‑gene
        adaptive blending.

    scale_features : bool, default True
        Whether to scale each gene to (approximately) unit variance.

    robust_scale : bool, default True
        Use MAD‑based scaling (more robust to the many zeros) when
        ``scale_features`` is True.  If False, classic standard‑deviation
        scaling is used.

    dropout_alpha : bool, default True
        Turn on per‑cell adaptive blending.

    gene_dropout_alpha : bool, default True
        Turn on per‑gene adaptive blending (high‑dropout genes are smoothed
        more).

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Load data as a dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣ Square‑root variance‑stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣ Optional per‑gene scaling (unit variance)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_mad(X_sqrt)
            if verbose:
                print("[magic_denoise] robust (MAD) scaling applied")
        else:
            X_scaled, gene_scale = _scale_features_std(X_sqrt)
            if verbose:
                print("[magic_denoise] standard‑deviation scaling applied")
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣ Build the k‑NN graph on the scaled √‑values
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
    diff_op = graph.diff_op               # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣ Data used for diffusion (Nystrom embedding if approx.)
    # ------------------------------------------------------------------
    if solver == "approximate":
        base_data = graph.data_nu          # low‑dim Nystrom embedding
    else:
        base_data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣ Two diffusion depths (short & long)
    # ------------------------------------------------------------------
    t_small = max(1, int(np.floor(t * 0.5)))
    t_large = max(1, int(np.ceil(t * 1.5)))
    if t_large == t_small:
        t_large = t_small + 1
    if verbose:
        print(f"[magic_denoise] diffusion timesteps – small:{t_small}, large:{t_large}")

    # ------------------------------------------------------------------
    # 6️⃣ Diffuse both depths in the low‑dim space
    # ------------------------------------------------------------------
    data_small = _diffuse_data(base_data.copy(), diff_op, t_small)
    data_large = _diffuse_data(base_data.copy(), diff_op, t_large)

    # ------------------------------------------------------------------
    # 7️⃣ Continuous per‑cell depth weighting from min‑max zero‑fraction
    # ------------------------------------------------------------------
    zero_frac = np.mean(X_arr == 0, axis=1)           # shape (n_cells,)
    z_min = zero_frac.min()
    z_max = zero_frac.max()
    if z_max - z_min > 0:
        depth_weight = (zero_frac - z_min) / (z_max - z_min)
    else:
        depth_weight = np.zeros_like(zero_frac)
    depth_weight = np.clip(depth_weight, 0.0, 1.0)    # safety

    # ------------------------------------------------------------------
    # 8️⃣ Blend the two diffusions **in the low‑dim space**
    # ------------------------------------------------------------------
    depth_weight_col = depth_weight[:, None]          # (n_cells,1)
    data_comb = (1.0 - depth_weight_col) * data_small + depth_weight_col * data_large

    # ------------------------------------------------------------------
    # 9️⃣  Map back to the full gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        diff_scaled = graph.inverse_transform(data_comb, columns=None)
    else:
        diff_scaled = data_comb
    diff_scaled = scprep.utils.toarray(diff_scaled)

    # ------------------------------------------------------------------
    # 1️⃣0️⃣ Undo gene‑wise scaling (return to √‑space)
    # ------------------------------------------------------------------
    diff_sqrt = diff_scaled * gene_scale          # broadcasting over genes

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Compute adaptive per‑cell blending factors (α_cell)
    # ------------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr, base_alpha=alpha, max_alpha=max_alpha, min_alpha=min_alpha
        )
    else:
        cell_alpha = np.full(n_cells, np.clip(alpha, min_alpha, max_alpha), dtype=np.float64)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Compute adaptive per‑gene blending factors (α_gene)
    # ------------------------------------------------------------------
    if gene_dropout_alpha:
        gene_alpha = _gene_dropout_alpha(
            X_arr, base_alpha=alpha, max_alpha=max_alpha, min_alpha=min_alpha
        )
    else:
        gene_alpha = np.full(n_genes, np.clip(alpha, min_alpha, max_alpha), dtype=np.float64)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Combine the two blend‑weights (take the stronger of the two)
    # ------------------------------------------------------------------
    blend_factor = np.maximum(cell_alpha[:, None], gene_alpha[None, :])  # shape (n_cells,n_genes)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Linear blend of raw and diffused √‑values
    # ------------------------------------------------------------------
    blended_sqrt = X_sqrt + blend_factor * (diff_sqrt - X_sqrt)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Library‑size normalise the blended √‑matrix (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 1️⃣6️⃣ Inverse √‑transform + restore original library size
    # ------------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)                        # (n_cells,)
    safe_libsize = np.where(original_libsize == 0, 1.0, original_libsize)
    denoised = np.square(blended_norm) * safe_libsize[:, None]

    # ------------------------------------------------------------------
    # 1️⃣7️⃣ Clip tiny negatives (numerical drift) to zero
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣8️⃣ Shrinkage of very small positive values (optional adaptive β)
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        pos_vals = denoised[denoised > 0]
        beta = float(np.quantile(pos_vals, 0.05)) if pos_vals.size else 0.0
        if verbose:
            print(f"[magic_denoise] adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print(f"[magic_denoise] applying shrinkage (β={beta:.5g})")
        denoised = _shrink_small_values(denoised, beta)

    # ------------------------------------------------------------------
    # 1️⃣9️⃣ Return the denoised matrix (same shape as the input)
    # ------------------------------------------------------------------
    return denoised
