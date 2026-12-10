# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
#  (adds HVG selection + adaptive blending)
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
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features(X: np.ndarray, eps: float = 1e-12):
    """
    Scale each column (gene) to unit standard deviation.
    Zero‑variance columns receive a scale of 1.

    Returns
    -------
    X_scaled, scale
        Scaled matrix and the 1‑D array of scaling factors.
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _select_hvgs(var: np.ndarray, n_hvg: int):
    """
    Return the indices of the `n_hvg` most variable genes.
    If the requested number exceeds the number of genes the full set
    is returned.
    """
    n_genes = var.shape[0]
    n_hvg = min(int(n_hvg), n_genes)
    if n_hvg == n_genes:
        return np.arange(n_genes)
    # argpartition is O(n) – fastest way to get top‑k
    idx = np.argpartition(var, -n_hvg)[-n_hvg:]
    # keep original order (optional, not required for graph)
    return np.sort(idx)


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
    alpha: float = 0.4,
    scale_features: bool = True,
    n_hvg: int = 2000,
    use_hvg: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts with a MAGIC‑style diffusion
    (reverse‑normalisation, per‑gene scaling and optional HVG selection).

    The pipeline
    -----------------
    1️⃣  √‑variance‑stabilising transform (no library‑size normalisation yet).  
    2️⃣  (optional) high‑variance‑gene (HVG) selection for graph construction.  
    3️⃣  Optional per‑gene scaling to unit variance in √‑space.  
    4️⃣  Build a k‑NN graph on the (scaled) HVGs.  
    5️⃣  Diffuse the *full* (scaled) √‑matrix using the diffusion operator.  
    6️⃣  Undo the gene‑wise scaling.  
    7️⃣  Linear blend of raw √‑values and diffused √‑values (`alpha`).  
    8️⃣  Library‑size normalise the blend (rows → sum = 1) while keeping the √‑library size.  
    9️⃣  Inverse √‑transform + restore the original library size.  
    🔟  Optional shrinkage of very small positive values (`beta_shrink`) – crucial for
        a low Poisson NLL.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph parameters.
    beta_shrink : float, default 0.08
        Strength of the post‑processing shrinkage (set to 0 to disable).
    alpha : float, default 0.4
        Weight of the diffused signal in the linear blend.
    scale_features : bool, default True
        Whether to scale each gene to unit variance in √‑space.
    n_hvg : int, default 2000
        Number of highly‑variable genes used for graph construction.
        Ignored if ``use_hvg=False``.
    use_hvg : bool, default True
        Toggle high‑variance‑gene selection.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣ Square‑root variance‑stabilising transform (no normalisation yet)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 2️⃣ (optional) HVG selection – done on the *unscaled* √ values
    # --------------------------------------------------------------
    if use_hvg:
        gene_var = np.var(X_sqrt, axis=0)
        hvg_idx = _select_hvgs(gene_var, n_hvg)
    else:
        hvg_idx = None

    # --------------------------------------------------------------
    # 3️⃣ Optional per‑gene scaling (unit variance in √‑space)
    # --------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # --------------------------------------------------------------
    # 4️⃣ Build the k‑NN graph on the (scaled) HVGs
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # data used for graph construction
    graph_data = X_scaled if hvg_idx is None else X_scaled[:, hvg_idx]

    graph = graphtools.Graph(
        graph_data,
        n_pca=n_pca if graph_data.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op          # row‑stochastic sparse matrix (cells×cells)

    # --------------------------------------------------------------
    # 5️⃣ Diffuse the *full* √‑matrix (scaled) using the diffusion operator
    # --------------------------------------------------------------
    # The diffusion operator can be applied directly to any cell‑feature matrix.
    data = X_scaled
    for _ in range(t):
        data = diff_op.dot(data)
    diffused_scaled = data          # shape (cells, genes)

    # --------------------------------------------------------------
    # 6️⃣ Undo gene‑wise scaling → diffused √‑values
    # --------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcasting over columns

    # --------------------------------------------------------------
    # 7️⃣ Linear blend of raw and diffused √‑values
    # --------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 8️⃣ Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # ``libsize_sqrt`` is a 1‑D array (length = n_cells)

    # --------------------------------------------------------------
    # 9️⃣ Inverse √‑transform + restore original library size
    # --------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]

    # --------------------------------------------------------------
    # 🔟 Clip tiny negatives that may arise from numerical noise
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Optional shrinkage of very small positive values (helps Poisson loss)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying shrinkage (beta = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
