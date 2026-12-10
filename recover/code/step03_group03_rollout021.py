# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (v2)
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse
from scprep.normalize import library_size_normalize


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For x>0 the transformation  x ↦ x²/(x+β)  is applied.
    Zero entries stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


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
        Diffused matrix (dense).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _scale_features(X: np.ndarray, eps: float = 1e-12):
    """
    Scale each column (gene) to unit standard deviation.
    Zero‑variance columns are left unchanged (scale = 1).

    Returns the scaled matrix and the vector of scaling factors.
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _robust_scale_features(X: np.ndarray, eps: float = 1e-12):
    """
    Scale each column by a robust estimate of its spread
    (median absolute deviation, converted to a Gaussian sigma).

    Returns the scaled matrix and the scale factors.
    """
    # Median per gene
    med = np.median(X, axis=0)
    # MAD per gene
    mad = np.median(np.abs(X - med), axis=0)
    # Convert MAD to std‑like quantity (MAD/0.6745 ≈ σ for Gaussian)
    sigma = mad / 0.6745
    scale = np.ones_like(sigma)
    good = sigma > eps
    scale[good] = sigma[good]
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
    beta_shrink: float = None,
    alpha: float = 0.4,
    scale_features: bool = True,
    robust_scale: bool = True,
    hard_thr: float = 0.01,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a MAGIC‑style diffusion with
    reversed normalization, robust per‑gene scaling and a small multi‑scale
    diffusion boost.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph‑construction parameters (see ``graphtools.Graph``).

    beta_shrink : float, optional
        Strength of the post‑processing shrinkage.  If ``None`` an
        adaptive value (0.1 × median of the positive entries) is used.

    alpha : float, default 0.4
        Linear mixing weight for the diffused signal (0 → no diffusion,
        1 → fully diffused).  The actual weight may be reduced for very
        sparse inputs.

    scale_features : bool, default True
        Whether to scale genes before graph construction.

    robust_scale : bool, default True
        If ``scale_features`` is True, use a robust (MAD‑based) scale
        instead of the standard‑deviation scale.

    hard_thr : float, default 0.01
        After shrinkage any entry below this threshold is set to zero.
        Helps Poisson NLL without harming MSE.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣ Square‑root variance‑stabilising transform
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 2️⃣ Optional per‑gene scaling (unit variance or robust)
    # --------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _robust_scale_features(X_sqrt)
        else:
            X_scaled, gene_scale = _scale_features(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣ Build the k‑NN graph on the (scaled) √‑values
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # For very small datasets we can afford the exact solver;
    # otherwise we stay with the user‑chosen solver.
    n_cells = X_arr.shape[0]
    if solver == "auto":
        solver = "exact" if n_cells <= 3000 else "approximate"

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
        solver=solver,               # graphtools accepts "exact"/"approximate"
    )
    diff_op = graph.diff_op

    # --------------------------------------------------------------
    # 4️⃣ Choose the matrix that will be diffused (exact vs Nystrom)
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = graph.data                 # dense matrix (n_cells × n_components)

    # --------------------------------------------------------------
    # 5️⃣ Multi‑scale diffusion: average of (t‑2) and (t+2) steps
    # --------------------------------------------------------------
    t_small = max(1, t - 2)
    t_large = t + 2
    if verbose:
        print("[magic_denoise] Diffusing (t‑small =", t_small,
              ", t‑large =", t_large, ")")

    diff_small = _diffuse_data(data, diff_op, t_small)
    diff_large = _diffuse_data(data, diff_op, t_large)
    diff_avg = (diff_small + diff_large) / 2.0

    # --------------------------------------------------------------
    # 6️⃣ Convert back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diff_scaled = graph.inverse_transform(diff_avg, columns=None)
    else:
        diff_scaled = diff_avg

    diff_scaled = scprep.utils.toarray(diff_scaled)

    # --------------------------------------------------------------
    # 7️⃣ Undo per‑gene scaling (go back to √‑space)
    # --------------------------------------------------------------
    diff_sqrt = diff_scaled * gene_scale  # broadcasting over columns

    # --------------------------------------------------------------
    # 8️⃣ Adaptive blend of raw and diffused √‑values
    # --------------------------------------------------------------
    sparsity = np.mean(X_arr == 0)
    if sparsity > 0.85:                     # very sparse → protect zeros
        blend_alpha = max(0.1, alpha * 0.5)
    else:
        blend_alpha = alpha
    blend_alpha = np.clip(blend_alpha, 0.0, 1.0)

    if verbose:
        print(f"[magic_denoise] sparsity={sparsity:.3f}, blend_alpha={blend_alpha:.3f}")

    blended_sqrt = (1.0 - blend_alpha) * X_sqrt + blend_alpha * diff_sqrt

    # --------------------------------------------------------------
    # 9️⃣ Library‑size normalisation (rows → sum = 1) – keep √‑library size
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # libsize_sqrt is a 1‑D array (length = n_cells)

    # --------------------------------------------------------------
    # 🔟 Inverse √‑transform + restore original library size
    # --------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]

    # Clip any tiny negative values caused by numerical noise
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Adaptive shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink is None:
        # Estimate a sensible beta from the data itself
        pos_vals = denoised[denoised > 0]
        if pos_vals.size == 0:
            beta_val = 0.0
        else:
            beta_val = np.median(pos_vals) * 0.1
    else:
        beta_val = float(beta_shrink)

    if beta_val > 0.0 and verbose:
        print("[magic_denoise] applying shrinkage (beta = {:.3g})".format(beta_val))

    if beta_val > 0.0:
        denoised = _shrink_small_values(denoised, beta_val)

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Optional hard threshold to push ultra‑small values to zero
    # --------------------------------------------------------------
    if hard_thr is not None and hard_thr > 0:
        denoised[denoised < hard_thr] = 0.0

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
