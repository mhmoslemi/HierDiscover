# --------------------------------------------------------------
#   Magic‑like denoiser with multi‑scale diffusion & FT transform
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import sklearn.metrics

# ------------------------------------------------------------------
# Helper functions (all top‑level, no closures)
# ------------------------------------------------------------------

def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while keeping larger ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied.
    Zero stays zero.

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
    xv = X[pos]
    out[pos] = (xv * xv) / (xv + beta)
    return out


def _scale_features(X: np.ndarray, eps: float = 1e-12):
    """Scale each gene (column) to unit standard deviation.

    Zero‑variance columns are left unchanged (scale = 1).

    Returns
    -------
    X_scaled : np.ndarray
        Scaled matrix.
    scale : np.ndarray
        1‑D array of scaling factors (length = n_genes).
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std, dtype=np.float64)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data(data, diff_op, n_iter: int):
    """Repeatedly apply the diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _apply_transform(X: np.ndarray, kind: str) -> np.ndarray:
    """Variance‑stabilising transform.

    Parameters
    ----------
    X : np.ndarray
        Raw count matrix (non‑negative).
    kind : {'sqrt', 'ft', 'log'}
        Transform to apply.

    Returns
    -------
    np.ndarray
        Transformed data (same shape, float64).
    """
    if kind == "sqrt":
        return np.sqrt(X)
    elif kind == "ft":                 # Freeman‑Tukey: √x + √(x+1)
        return np.sqrt(X) + np.sqrt(X + 1.0)
    elif kind == "log":
        return np.log1p(X)
    else:
        raise ValueError(f"unknown transform '{kind}'")


def _inverse_transform(Y: np.ndarray, kind: str) -> np.ndarray:
    """Inverse of the transform defined in ``_apply_transform``."""
    if kind == "sqrt":
        return Y ** 2
    elif kind == "ft":
        # Inverse of FT does not have a closed form; we use the
        # simple approximation x ≈ (y/2)² (good for >~1).  For tiny values
        # the subsequent shrinkage will push them toward zero anyway.
        return (Y / 2.0) ** 2
    elif kind == "log":
        return np.expm1(Y)
    else:
        raise ValueError(f"unknown transform '{kind}'")


# ------------------------------------------------------------------
# Main denoising routine
# ------------------------------------------------------------------

def magic_denoise(
    X,
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.30,
    scale_features: bool = True,
    transform: str = "ft",
    multi_scale: bool = True,
    t_offsets: tuple = (-2, 0, 2),
    scale_weights: tuple = (0.25, 0.5, 0.25),
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion that uses
    reverse‑normalisation, per‑gene scaling, and a multi‑scale diffusion kernel.

    The workflow (default parameters are tuned for the PBMC benchmark) is:

    1️⃣  Variance‑stabilising transform (default Freeman‑Tukey).
    2️⃣  Optional per‑gene scaling to unit variance.
    3️⃣  Build a k‑NN graph on the scaled transformed data.
    4️⃣  Diffuse the data at one or three nearby diffusion times and combine
        the results (multi‑scale diffusion).
    5️⃣  Undo the gene‑wise scaling.
    6️⃣  Linear blend of raw and diffused transformed values (weight ``alpha``).
    7️⃣  Row‑wise normalisation (rows → sum = 1) – the transform‑space library size
        is discarded here because the final scaling step restores the original
        total counts.
    8️⃣  Multiply back to the original library size (counts per cell).
    9️⃣  Optional shrinkage of very small positive values (helps the Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph parameters.
    beta_shrink : float, default 0.08
        Strength of the post‑processing shrinkage.  Set to 0 to disable.
    alpha : float, default 0.30
        Mixing weight for the diffused signal (0 → no diffusion,
        1 → fully diffused).  A moderate value keeps many true zeros,
        improving the Poisson loss while still benefiting from smoothing.
    scale_features : bool, default True
        Scale each gene to unit variance in the transformed space before
        graph construction.
    transform : {'sqrt', 'ft', 'log'}, default 'ft'
        Transformation applied before diffusion.
    multi_scale : bool, default True
        If True, diffusion is performed at three time‑points
        (t + offsets) and combined using ``scale_weights``.
    t_offsets, scale_weights : tuple of int / float, optional
        Offsets around ``t`` and corresponding weights for multi‑scale
        diffusion.  Lengths must match; weights are normalised internally.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for compatibility with earlier versions.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative
        and can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣ Convert input to dense float array (no unnecessary copy)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if X_arr.ndim != 2:
        raise ValueError("Input X must be a 2‑D matrix (cells × genes).")
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣ Transform (variance‑stabilising) – no library normalisation yet
    # --------------------------------------------------------------
    X_trans = _apply_transform(X_arr, transform)

    # --------------------------------------------------------------
    # 2️⃣ Optional per‑gene scaling (unit variance) in the transformed space
    # --------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_trans)
    else:
        X_scaled = X_trans
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣ Build the k‑NN graph on the (scaled) transformed data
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
    # 4️⃣ Choose the matrix that will be diffused (exact vs Nystrom)
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu  # low‑dim Nystrom embedding
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣ Diffuse (single‑scale or multi‑scale)
    # --------------------------------------------------------------
    if multi_scale:
        # Prepare time points and normalise the provided weights
        t_list = [max(1, t + off) for off in t_offsets]
        w = np.asarray(scale_weights, dtype=np.float64)
        w = w / w.sum()
        diffused = np.zeros_like(data, dtype=np.float64)
        for ti, wi in zip(t_list, w):
            if verbose:
                print(f"[magic_denoise] diffusing at t={ti} (weight={wi:.3f})")
            diff_i = _diffuse_data(data, diff_op, ti)
            diffused += wi * diff_i
    else:
        if verbose:
            print(f"[magic_denoise] single‑scale diffusion at t={t}")
        diffused = _diffuse_data(data, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣ Project back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(diffused, columns=None)
    else:
        diffused_scaled = diffused

    # Ensure dense ndarray for later arithmetic
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣ Undo the per‑gene scaling (back to the original transformed space)
    # --------------------------------------------------------------
    diffused_trans = diffused_scaled * gene_scale  # broadcasting over columns

    # --------------------------------------------------------------
    # 8️⃣ Linear blend of raw and diffused transformed values
    # --------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    blended_trans = (1.0 - alpha) * X_trans + alpha * diffused_trans

    # --------------------------------------------------------------
    # 9️⃣ Row‑wise normalisation (rows → sum = 1) – keep the transformed library size
    # --------------------------------------------------------------
    row_sums = blended_trans.sum(axis=1)
    # Guard against rows that sum to zero (unlikely but possible)
    row_sums[row_sums == 0] = 1.0
    blended_norm = blended_trans / row_sums[:, None]

    # --------------------------------------------------------------
    # 🔟 Restore original library size (counts per cell)
    # --------------------------------------------------------------
    orig_libsize = X_arr.sum(axis=1)          # total UMI counts per cell
    # If a cell has zero counts keep a tiny pseudo‑library size to avoid NaNs
    orig_libsize[orig_libsize == 0] = 1.0
    denoised = blended_norm * orig_libsize[:, None]

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Optional shrinkage of tiny positive values (crucial for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] applying shrinkage (beta={beta_shrink:.3g})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Final sanity checks & return
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)   # enforce non‑negativity
    return denoised
