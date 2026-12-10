# --------------------------------------------------------------
#  Enhanced reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse
import sklearn.metrics  # imported for compatibility – not used here


def _vst_transform(X: np.ndarray, eps: float = 0.375) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.

    y = sqrt(x + eps)      (eps = 3/8 gives the classic Anscombe transform)

    Parameters
    ----------
    X : np.ndarray
        Raw count matrix (non‑negative).
    eps : float, default 0.375
        Small constant added before the square‑root.

    Returns
    -------
    np.ndarray
        Transformed matrix, same shape as ``X``.
    """
    return np.sqrt(X + eps)


def _vst_inverse(Y: np.ndarray, eps: float = 0.375) -> np.ndarray:
    """
    Inverse of the Anscombe transform used above.

    x = max(0, y**2 – eps)

    Parameters
    ----------
    Y : np.ndarray
        Transformed matrix.
    eps : float, default 0.375
        Same constant that was used in the forward transform.

    Returns
    -------
    np.ndarray
        Approximate denoised counts (non‑negative).
    """
    X = np.square(Y) - eps
    np.maximum(X, 0, out=X)
    return X


def _scale_features(X: np.ndarray, eps: float = 1e-12):
    """
    Scale each gene (column) to unit standard deviation.
    Zero‑variance columns keep a scale of 1.

    Returns
    -------
    X_scaled : np.ndarray
        Scaled matrix.
    scale : np.ndarray
        Per‑gene scaling factors (used later to undo the scaling).
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Quadratic shrinkage for tiny positive entries.
    For x>0:  x ↦ x² / (x + β) .  Zero stays zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix.
    beta : float
        Shrinkage strength.

    Returns
    -------
    np.ndarray
        Matrix with compressed small values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse_data(data, diff_op, n_iter):
    """
    Apply diffusion operator `diff_op` repeatedly ``n_iter`` times.
    Simple repeated multiplication works because ``diff_op`` is row‑stochastic.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 4,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.05,
    hard_shrink_thresh: float = 0.1,
    alpha: float = 0.30,
    scale_features: bool = True,
    vst: str = "anscombe",
    eps_vst: float = 0.375,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    respects the “reverse‑normalisation” protocol and includes a few
    performance‑enhancing tweaks.

    Parameters
    ----------
    X : array‑like (cells × genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : graphtools options.
    solver : {{'approximate', 'exact'}}
        Diffusion matrix construction; ``approximate`` (Nystrom) is much
        faster for > 1 k cells and is the default.
    beta_shrink : float, default 0.05
        Strength of the quadratic shrinkage applied after inversion.
    hard_shrink_thresh : float, default 0.1
        Values smaller than this are set to zero after the quadratic shrink.
        Set to 0 to disable hard‑thresholding.
    alpha : float ∈ [0, 1], default 0.30
        Linear blend weight for the diffused signal:
        ``output = (1‑α)·raw + α·diffused``.
    scale_features : bool, default True
        If True, genes are scaled to unit variance in the transformed space
        before graph construction.
    vst : {{'sqrt', 'anscombe'}}, default 'anscombe'
        Choice of variance‑stabilising transform.
    eps_vst : float, default 0.375
        ``ε`` used in the Anscombe transform (ignored when ``vst='sqrt'``).
    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative
        and can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling – dense float array, no copy if already suitable
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (VST)
    # ------------------------------------------------------------------
    if vst == "anscombe":
        X_vst = _vst_transform(X_arr, eps=eps_vst)
    elif vst == "sqrt":
        # plain square‑root (equivalent to eps=0)
        X_vst = np.sqrt(X_arr)
        eps_vst = 0.0  # keep track for the inverse step
    else:
        raise ValueError("Unsupported vst type: choose 'sqrt' or 'anscombe'")

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance) in VST space
    # ------------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_vst, eps=1e-12)
    else:
        X_scaled = X_vst
        gene_scale = np.ones(X_vst.shape[1], dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on (scaled) VST values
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
    # 4️⃣  Choose the data matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nystrom‑approximate representation (much faster for large data)
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse for ``t`` steps (simple repeated multiplication)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Project back to gene space if we used the Nystrom approximation
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling (back to VST space)
    # ------------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale  # broadcast over genes

    # ------------------------------------------------------------------
    # 8️⃣  Linear blend of raw and diffused VST values
    # ------------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    blended_vst = (1.0 - alpha) * X_vst + alpha * diffused_vst

    # ------------------------------------------------------------------
    # 9️⃣  Library‑size normalisation (rows → sum = 1) while keeping the
    #     VST‑library size (sum of transformed values per cell)
    # ------------------------------------------------------------------
    blended_norm, libsize_vst = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 🔟  Inverse VST + restore original library size (via the stored
    #     per‑cell VST library size)
    # ------------------------------------------------------------------
    denoised = _vst_inverse(blended_norm, eps=eps_vst)
    # The inverse transform gives us a *fraction* of counts; multiply by the
    # original library size in the VST space to keep the per‑cell total
    # consistent with the reverse‑normalisation logic.
    denoised = denoised * libsize_vst[:, None]

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Post‑processing: quadratic shrinkage and optional hard‑threshold
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] quadratic shrinkage (β={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    if hard_shrink_thresh > 0.0:
        if verbose:
            print(f"[magic_denoise] hard threshold at {hard_shrink_thresh}")
        denoised[denoised < hard_shrink_thresh] = 0.0

    # Clip any lingering negatives (should not happen, but safe)
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Return the final dense array
    # ------------------------------------------------------------------
    return denoised
