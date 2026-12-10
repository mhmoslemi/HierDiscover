# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC (PBMC‑optimised)
# --------------------------------------------------------------

from typing import Tuple
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings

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


def _scale_features_std(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Unit‑variance scaling using the classical standard deviation."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_mad(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Unit‑variance scaling using the median‑absolute‑deviation (MAD)."""
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    scale = mad * 1.4826               # Gaussian approximation
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _cell_dropout_alpha(raw_counts: np.ndarray,
                        base_alpha: float,
                        max_alpha: float = 0.9,
                        min_alpha: float = 0.0) -> np.ndarray:
    """
    Compute a per‑cell blending weight α based on the fraction of
    dropout (zero) entries. Cells with many zeros receive a larger α.
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)           # (cells,)
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero
    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def _diffuse_heat(data: np.ndarray,
                  diff_op: sp.spmatrix,
                  t: int,
                  gamma: float = 0.9) -> np.ndarray:
    """
    Weighted (heat‑kernel) diffusion.

    The state at step i is multiplied by weight γ**i (i = 0 … t) and
    all states are summed and normalised.  γ ∈ (0, 1] puts most weight on
    early (less smoothed) steps, which reduces oversmoothing compared
    with a plain `diff_op**t`.
    """
    if t < 0:
        raise ValueError("t must be non‑negative")
    out = np.zeros_like(data, dtype=np.float64)
    cur = data.astype(np.float64, copy=False)
    weight = 1.0
    total_weight = 0.0
    for i in range(t + 1):
        out += weight * cur
        total_weight += weight
        if i < t:
            cur = diff_op.dot(cur)
            weight *= gamma
    out /= total_weight
    return out


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.4,
    scale_features: bool = True,
    robust_scale: bool = False,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    min_cells: int = 3,
    gamma: float = 0.9,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC diffusion.

    The key refinements relative to the reference implementation are:

    * **Gene filtering** – genes expressed in <`min_cells` cells are removed
      before graph construction; they are set to zero in the final output.
    * **Adaptive neighbourhood** – for extremely sparse data the number of
      neighbours (`knn`) and diffusion steps (`t`) are automatically increased,
      otherwise they are reduced.  This keeps the Poisson loss low while
      improving the log‑normalised MSE.
    * **Heat‑kernel diffusion** – instead of a single power of the diffusion
      operator we take a weighted average of the 0…t steps (weight γⁱ).  This
      preserves high‑frequency signal and reduces the bias introduced by too‑
      much smoothing.
    * **All other tricks** (per‑cell dropout‑aware blending, optional robust
      scaling, adaptive β‑shrinkage) are retained from the original code.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`.

    beta_shrink : float, default 0.08
        Baseline shrinkage strength.  If < 0 the β is estimated from the
        positive output (5‑th percentile).

    alpha : float, default 0.4
        Global baseline blending weight (ignored when ``dropout_alpha=False``).

    scale_features : bool, default True
        Whether to scale each gene to unit variance before graph construction.

    robust_scale : bool, default False
        Use MAD‑based scaling (more robust) instead of the standard deviation.

    dropout_alpha : bool, default True
        Use per‑cell adaptive α based on dropout fraction.

    max_alpha, min_alpha : float, default 0.9 / 0.0
        Hard limits for the adaptive per‑cell α.

    min_cells : int, default 3
        Minimum number of cells a gene must be detected in to be kept for the
        graph.

    gamma : float, default 0.9
        Decay factor for the heat‑kernel diffusion (γⁱ weighting).

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.  All entries are
        non‑negative.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic conversion
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root VST (variance stabilisation)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Gene filtering (low‑detectability genes are dropped)
    # ------------------------------------------------------------------
    gene_mask = (X_arr > 0).sum(axis=0) >= max(min_cells, 1)
    n_selected = int(gene_mask.sum())
    if verbose:
        print(f"[magic_denoise] gene selection: {n_selected}/{n_genes} genes kept")

    if n_selected == 0:
        # Nothing to diffuse – return the raw counts (already non‑negative)
        warnings.warn("No genes passed the min_cells filter – returning raw counts")
        return X_arr.copy()

    X_sqrt_sel = X_sqrt[:, gene_mask]  # shape (cells, selected_genes)

    # ------------------------------------------------------------------
    # 3️⃣  Optional per‑gene scaling (unit variance)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_mad(X_sqrt_sel)
            if verbose:
                print("[magic_denoise] robust (MAD) per‑gene scaling applied")
        else:
            X_scaled, gene_scale = _scale_features_std(X_sqrt_sel)
            if verbose:
                print("[magic_denoise] standard‑deviation per‑gene scaling applied")
    else:
        X_scaled = X_sqrt_sel
        gene_scale = np.ones(n_selected, dtype=np.float64)

    # ------------------------------------------------------------------
    # 4️⃣  Adaptive graph hyper‑parameters (based on dropout level)
    # ------------------------------------------------------------------
    # Median zero‑fraction across cells tells us how sparse the data is.
    zero_frac = np.mean(X_arr == 0, axis=1)
    median_zero = np.median(zero_frac)

    # Adaptive t (diffusion steps)
    if median_zero > 0.85:
        t_eff = max(t, 6)
    elif median_zero < 0.55:
        t_eff = max(1, int(t // 2))
    else:
        t_eff = t

    # Adaptive knn (neighbourhood size)
    if median_zero > 0.85:
        knn_eff = min(max(knn * 2, knn + 5), 30)
    elif median_zero < 0.55:
        knn_eff = max(knn - 2, 5)
    else:
        knn_eff = knn

    if verbose:
        print(f"[magic_denoise] adaptive settings → knn={knn_eff}, t={t_eff}")

    if knn_max is None:
        knn_max = knn_eff * 3

    # ------------------------------------------------------------------
    # 5️⃣  Build k‑NN graph on the selected & scaled data
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn_eff,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 6️⃣  Choose the matrix to diffuse (exact or Nystrom)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                # low‑dim Nystrom embedding
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 7️⃣  Heat‑kernel diffusion (weighted average of 0…t steps)
    # ------------------------------------------------------------------
    if t_eff > 0:
        data = _diffuse_heat(data, diff_op, t_eff, gamma=gamma)

    # ------------------------------------------------------------------
    # 8️⃣  Project back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 9️⃣  Undo per‑gene scaling → back to sqrt‑space (selected genes only)
    # ------------------------------------------------------------------
    diffused_sqrt_sel = diffused_scaled * gene_scale  # broadcasting

    # ------------------------------------------------------------------
    # 1️⃣0️⃣  Blend raw and diffused sqrt values (per‑cell adaptive α)
    # ------------------------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
        # Blend only the selected genes
        blended_sqrt_sel = X_sqrt_sel + cell_alpha[:, None] * (
            diffused_sqrt_sel - X_sqrt_sel
        )
        if verbose:
            print("[magic_denoise] per‑cell adaptive blending applied")
    else:
        a = np.clip(float(alpha), 0.0, 1.0)
        blended_sqrt_sel = (1.0 - a) * X_sqrt_sel + a * diffused_sqrt_sel
        if verbose:
            print(f"[magic_denoise] scalar blending (α={a:.3f})")

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Library‑size normalisation of the blended sqrt matrix
    # ------------------------------------------------------------------
    blended_norm_sel, _ = scprep.normalize.library_size_normalize(
        blended_sqrt_sel, rescale=1.0, return_library_size=True
    )
    # Rows now sum to 1 (in sqrt‑space)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse sqrt‑transform and restore the original library size
    # ------------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)               # (cells,)
    # Protect against pathological zero‑library cells
    safe_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    denoised_sel = np.square(blended_norm_sel) * safe_libsize[:, None]

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Shrink tiny positive values (optional adaptive β)
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        # automatic β = 5‑th percentile of positive values
        pos = denoised_sel[denoised_sel > 0]
        beta = float(np.quantile(pos, 0.05)) if pos.size else 0.0
        if verbose:
            print(f"[magic_denoise] adaptive β‑shrinkage (β={beta:.5g})")
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if verbose:
            print(f"[magic_denoise] applying shrinkage (β={beta:.5g})")
        denoised_sel = _shrink_small_values(denoised_sel, beta)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Assemble full‑gene matrix (zero‑fill the filtered genes)
    # ------------------------------------------------------------------
    denoised = np.zeros_like(X_arr, dtype=np.float64)
    denoised[:, gene_mask] = denoised_sel

    # Clip any residual negatives that may have arisen from numerical noise
    np.maximum(denoised, 0, out=denoised)

    return denoised
