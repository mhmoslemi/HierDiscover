# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
#  – centre per‑gene, build graph on HVGs, stronger smoothing
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse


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

    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _center_scale_features(
    X: np.ndarray, eps: float = 1e-12
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Center each gene (subtract mean) and scale to unit standard deviation.

    Zero‑variance genes are left unchanged (scale = 1, mean = 0).

    Returns
    -------
    X_scaled : np.ndarray
        Centered and scaled matrix.
    gene_mean : np.ndarray
        Per‑gene mean that was subtracted.
    gene_scale : np.ndarray
        Per‑gene scaling factor (standard deviation).
    """
    gene_mean = X.mean(axis=0)
    X_centered = X - gene_mean

    std = np.std(X_centered, axis=0)
    gene_scale = np.ones_like(std)
    good = std > eps
    gene_scale[good] = std[good]

    X_scaled = X_centered / gene_scale
    return X_scaled, gene_mean, gene_scale


def _select_hvg(variance: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Return the indices of the ``n_hvg`` most variable genes.

    Parameters
    ----------
    variance : np.ndarray
        1‑D array of per‑gene variances.
    n_hvg : int
        Number of highly‑variable genes to keep (must be ≤ len(variance)).

    Returns
    -------
    np.ndarray
        Integer array of selected column indices (unsorted).
    """
    if n_hvg >= variance.shape[0]:
        return np.arange(variance.shape[0])
    # argsort returns increasing order → take the tail
    return np.argpartition(variance, -n_hvg)[-n_hvg:]


def _diffuse_data(data, diff_op, n_iter):
    """
    Apply the diffusion operator ``diff_op`` repeatedly ``n_iter`` times.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps (power of the operator).

    Returns
    -------
    np.ndarray
        Diffused matrix, dense.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    knn: int = 12,
    t: int = 5,
    n_pca: int = 30,
    solver: str = "approximate",  # kept for compatibility – not used in this version
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.12,
    alpha: float = 0.5,
    scale_features: bool = True,
    center_features: bool = True,
    n_hvg: int = None,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    *reversed* normalisation, per‑gene centering/scaling and an HVG‑only graph.

    The workflow (default parameters are tuned for the PBMC benchmark) is:

    1️⃣  Square‑root variance‑stabilising transform (no library‑size normalisation).  
    2️⃣  Optional per‑gene centering (subtract mean) and scaling (unit variance).  
    3️⃣  Select a set of highly‑variable genes (HVGs) and build a k‑NN graph on them.  
    4️⃣  Diffuse the *full* √‑matrix (all genes) with the cell‑cell diffusion operator.  
    5️⃣  Undo the gene‑wise scaling/centering.  
    6️⃣  Linear blend of raw √‑values and the diffused √‑values (parameter ``alpha``).  
    7️⃣  Library‑size normalise the blend (rows → sum = 1) while keeping the √‑library size.  
    8️⃣  Inverse √‑transform + restore the original library size.  
    9️⃣  Optional shrinkage of tiny positive values (crucial for a low Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : graph parameters.
    beta_shrink : float, default 0.12
        Strength of the post‑processing shrinkage.  Set to 0 to disable.
    alpha : float, default 0.5
        Linear mixing weight for the diffused signal (0 → no diffusion,
        1 → fully diffused).  Values >0.5 give stronger smoothing.
    scale_features : bool, default True
        If True, each gene is scaled to unit variance in √‑space before graph construction.
    center_features : bool, default True
        If True, subtract the per‑gene mean in √‑space before scaling.
    n_hvg : int or None, default None
        Number of highly variable genes to use for graph construction.
        If ``None`` a heuristic (≈ 20 % of genes, capped at 2000) is used.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for compatibility with earlier versions.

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
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣ Square‑root VST (no normalisation yet)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 2️⃣ Optional centering & scaling (unit variance)
    # --------------------------------------------------------------
    if scale_features or center_features:
        X_scaled, gene_mean, gene_scale = _center_scale_features(
            X_sqrt, eps=1e-12
        )
    else:
        X_scaled = X_sqrt
        gene_mean = np.zeros(X_sqrt.shape[1], dtype=np.float64)
        gene_scale = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣ HVG selection on the *raw* √‑values (variance is a good proxy)
    # --------------------------------------------------------------
    if n_hvg is None:
        # heuristic: 20 % of the genes, capped at 2000
        n_hvg = min(2000, max(500, X_sqrt.shape[1] // 5))
    if n_hvg < X_sqrt.shape[1]:
        gene_variance = np.var(X_sqrt, axis=0)
        hvgs = _select_hvg(gene_variance, n_hvg)
    else:
        hvgs = np.arange(X_sqrt.shape[1])

    X_hvg_scaled = X_scaled[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣ Build the k‑NN graph on the selected HVGs
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_hvg_scaled,
        n_pca=n_pca if X_hvg_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    # --------------------------------------------------------------
    # 5️⃣ Diffuse the *full* (scaled) √‑matrix using the cell‑cell operator
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing (t = %d) ..." % t)
    diffused_scaled = X_scaled
    if t > 0:
        diffused_scaled = _diffuse_data(diffused_scaled, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣ Undo gene‑wise scaling and centering
    # --------------------------------------------------------------
    diffused_unscaled = diffused_scaled * gene_scale + gene_mean

    # Clip tiny negatives that may appear after the undo step
    np.maximum(diffused_unscaled, 0, out=diffused_unscaled)

    # --------------------------------------------------------------
    # 7️⃣ Linear blend of raw and diffused √‑values
    # --------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_unscaled

    # --------------------------------------------------------------
    # 8️⃣ Library‑size normalisation (rows → sum = 1) – keep √‑library size
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 9️⃣ Inverse √‑transform + restore original library size
    # --------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]

    # Guard against numerical negatives
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 🔟 Optional shrinkage of very small positive values (helps Poisson loss)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (beta = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
