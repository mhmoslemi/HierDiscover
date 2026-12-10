# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
#  (gene centering + optional Anscombe transform)
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse
import sklearn.metrics


def _vst_sqrt(X: np.ndarray) -> np.ndarray:
    """Square‑root variance stabilising transform."""
    return np.sqrt(X)


def _inv_vst_sqrt(Y: np.ndarray) -> np.ndarray:
    """Inverse of the sqrt VST."""
    return np.square(Y)


def _vst_anscombe(X: np.ndarray) -> np.ndarray:
    """Anscombe VST: 2·sqrt(x + 3/8).  Works well for very sparse counts."""
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inv_vst_anscombe(Y: np.ndarray) -> np.ndarray:
    """Approximate inverse of the Anscombe transform."""
    X = (Y / 2.0) ** 2 - 3.0 / 8.0
    X[X < 0] = 0.0
    return X


def _scale_center_features(
    X: np.ndarray, eps: float = 1e-12
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Zero‑center each column and scale to unit standard deviation.
    Columns with (near) zero variance are left unchanged (scale = 1, mean = 0).

    Returns
    -------
    X_scaled : np.ndarray
        (cells × genes) centred‑and‑scaled matrix.
    mean : np.ndarray
        Vector of gene means (length = n_genes).
    scale : np.ndarray
        Vector of gene standard deviations (length = n_genes).
    """
    mean = X.mean(axis=0)
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = (X - mean) / scale
    return X_scaled, mean, scale


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x > 0 the transformation  x ↦ x²/(x+β)  is applied.
    Zero entries stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data, diff_op, n_iter: int):
    """Apply the diffusion operator ``diff_op`` repeatedly ``n_iter`` times."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 4,
    n_pca: int = 80,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.4,
    scale_features: bool = True,
    center_features: bool = True,
    transform: str = "sqrt",
    eps_shrink: float = 1e-6,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    *reversed* normalisation, optional gene centring, and an optional Anscombe
    variance‑stabilising transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph
        construction / diffusion parameters (see ``graphtools.Graph``).

    beta_shrink : float, default 0.08
        Strength of the post‑processing shrinkage.  Set to 0 to disable.

    alpha : float, default 0.4
        Linear mixing weight for the diffused signal (0 → raw only,
        1 → fully diffused).

    scale_features : bool, default True
        If True, each gene is scaled to unit variance (after optional centring).

    center_features : bool, default True
        If True, genes are also zero‑centred before scaling.  This improves
        neighbourhood construction and usually reduces MSE.

    transform : {{'sqrt', 'anscombe'}}, default 'sqrt'
        Variance‑stabilising transform applied before graph construction.
        ``'sqrt'`` is the classic square‑root transform; ``'anscombe'`` is
        2·√(x + 3⁄8).

    eps_shrink : float, default 1e‑6
        After shrinkage, entries smaller than this are forced to zero – helps
        the Poisson metric.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Ensure a dense float array (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (no library‑size normalisation yet)
    # --------------------------------------------------------------
    if transform == "sqrt":
        X_vst = _vst_sqrt(X_arr)
        inv_vst = _inv_vst_sqrt
    elif transform == "anscombe":
        X_vst = _vst_anscombe(X_arr)
        inv_vst = _inv_vst_anscombe
    else:
        raise ValueError(f"Unsupported transform: {transform}")

    # Keep a copy of the raw VST data for later blending
    X_vst_raw = X_vst

    # --------------------------------------------------------------
    # 2️⃣  Per‑gene scaling / optional centring
    # --------------------------------------------------------------
    if scale_features:
        if center_features:
            X_scaled, gene_mean, gene_scale = _scale_center_features(X_vst)
        else:
            # Scale only
            std = np.std(X_vst, axis=0)
            gene_scale = np.ones_like(std)
            mask = std > 1e-12
            gene_scale[mask] = std[mask]
            X_scaled = X_vst / gene_scale
            gene_mean = np.zeros(X_vst.shape[1], dtype=np.float64)
    else:
        X_scaled = X_vst
        gene_mean = np.zeros(X_vst.shape[1], dtype=np.float64)
        gene_scale = np.ones(X_vst.shape[1], dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on the (scaled / centred) VST matrix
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
    # 4️⃣  Choose the matrix that will be diffused (exact vs Nystrom)
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣  Diffuse ``t`` steps
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  Project back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣  Undo scaling / centring to obtain diffused VST values
    # --------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale + gene_mean

    # --------------------------------------------------------------
    # 8️⃣  Linear blend of raw and diffused VST values
    # --------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    blended_vst = (1.0 - alpha) * X_vst_raw + alpha * diffused_vst

    # --------------------------------------------------------------
    # 9️⃣  Clip negatives that may arise from centring before inverse VST
    # --------------------------------------------------------------
    blended_vst[blended_vst < 0] = 0.0

    # --------------------------------------------------------------
    # 🔟  Library‑size normalise the blend (rows → sum = 1)
    #      while keeping the original VST library size.
    # --------------------------------------------------------------
    blended_norm, libsize_vst = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Inverse VST + restore the original (VST) library size
    # --------------------------------------------------------------
    denoised = inv_vst(blended_norm) * libsize_vst[:, None]

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Numerical artefacts may produce tiny negatives → clip
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Optional shrinkage of very small positive values.
    #       Crucial for keeping the Poisson NLL low.
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] applying shrinkage (beta = {beta_shrink:.3g})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Optional hard‑thresholding of negligible entries.
    # --------------------------------------------------------------
    if eps_shrink > 0.0:
        denoised[denoised < eps_shrink] = 0.0

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
