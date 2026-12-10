# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
#  (per‑gene diffusion weighting & optional MAD scaling)
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse
import sklearn.metrics


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied.
    Zero entries stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data, diff_op, n_iter):
    """Repeatedly apply a row‑stochastic diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _scale_features_std(X: np.ndarray, eps: float = 1e-12):
    """Scale each column to unit standard deviation (STD)."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_mad(X: np.ndarray, eps: float = 1e-12):
    """Scale each column to unit median‑absolute‑deviation (MAD)."""
    # MAD = median(|x - median(x)|)
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    scale = np.ones_like(mad)
    good = mad > eps
    scale[good] = mad[good]
    X_scaled = X / scale
    return X_scaled, scale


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
    beta_shrink: float = 0.07,
    alpha: float = 0.4,
    scale_features: bool = True,
    use_mad: bool = False,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    *reversed* normalisation and **per‑gene diffusion weighting**.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph parameters.
    beta_shrink : float, default 0.07
        Strength of the post‑processing shrinkage.  Set to 0 to disable.
    alpha : float, default 0.4
        Maximal diffusion weight (applied to the most variable genes).
    scale_features : bool, default True
        If True, each gene is scaled to unit variance (or MAD) before graph
        construction.
    use_mad : bool, default False
        If True, use MAD instead of STD for per‑gene scaling.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for backwards compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣ Square‑root variance‑stabilising transform (no library‑size normalisation)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣ Optional per‑gene scaling (unit STD or MAD)
    # ------------------------------------------------------------------
    if scale_features:
        if use_mad:
            X_scaled, gene_scale = _scale_features_mad(X_sqrt)
        else:
            X_scaled, gene_scale = _scale_features_std(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣ Build the k‑NN graph on the (scaled) √‑values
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
    # 4️⃣ Choose matrix to diffuse (exact vs Nystrom)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣ Diffuse ``t`` steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣ Project back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣ Undo gene‑wise scaling → diffused √‑values
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcast over columns

    # ------------------------------------------------------------------
    # 8️⃣ Per‑gene diffusion weight (more smoothing for variable genes)
    # ------------------------------------------------------------------
    # gene_scale holds the original per‑gene STD (or MAD).  Use it as a proxy
    # for variability.  Normalise it to [0, 1] and multiply by the global alpha.
    eps = 1e-12
    max_scale = gene_scale.max() if gene_scale.max() > eps else 1.0
    var_weights = gene_scale / max_scale                     # ∈[0,1]
    gene_alpha = np.clip(alpha * var_weights, 0.0, 1.0)       # per‑gene weight

    # Blend raw and diffused √‑values using the per‑gene weights
    blended_sqrt = X_sqrt * (1.0 - gene_alpha) + diffused_sqrt * gene_alpha

    # ------------------------------------------------------------------
    # 9️⃣ Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # ``libsize_sqrt`` is shape (n_cells,)

    # ------------------------------------------------------------------
    # 🔟 Inverse √‑transform + restore original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]

    # Clip possible tiny negative artefacts
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Optional shrinkage of very small positive values (helps Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying shrinkage (beta = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
