# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC‑style denoiser (v4)
# --------------------------------------------------------------
# Imports – allowed libraries only
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.metrics import mean_squared_error  # only for debugging, not used in final score
import warnings

# ------------------------------------------------------------------
# Helper functions (all top‑level, no closures)
# ------------------------------------------------------------------

def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Quadratically compress very small positive entries while leaving large
    ones unchanged.

    For each x>0:  x ↦ x²/(x+β)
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


def _diffuse_data_average(data, diff_op, n_iter: int):
    """
    Apply the diffusion operator ``diff_op`` repeatedly ``n_iter`` times
    and return the *average* of all intermediate states (including the original).

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Averaged diffused matrix (dense).
    """
    acc = data.astype(np.float64, copy=True)
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1)


def _robust_scale_features(X: np.ndarray, eps: float = 1e-12):
    """
    Scale each gene by a robust estimate of dispersion (MAD).  Columns with
    essentially zero MAD are left unchanged (scale = 1).

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes) – usually sqrt‑transformed counts.
    eps : float
        Small constant to avoid division by zero.

    Returns
    -------
    X_scaled : np.ndarray
        Scaled matrix (same shape as X).
    scale : np.ndarray
        Vector of per‑gene scaling factors.
    """
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)

    scale = mad.copy()
    low = scale < eps
    if np.any(low):
        # fallback to standard deviation where MAD is unreliable
        std = np.std(X[:, low], axis=0)
        scale[low] = np.where(std > eps, std, 1.0)

    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _sigmoid_gene_weight(detection: np.ndarray,
                         alpha: float = 0.5,
                         k: float = 40.0,
                         midpoint: float = 0.08) -> np.ndarray:
    """
    Compute a sigmoid‑shaped diffusion weight per gene from its detection
    fraction.

    weight = alpha / (1 + exp(-k * (detection - midpoint)))

    Parameters
    ----------
    detection : np.ndarray
        Fraction of cells with a non‑zero count for each gene (shape n_genes,).
    alpha : float
        Upper bound for the weight (≤1).
    k : float
        Sigmoid steepness. Larger → sharper transition.
    midpoint : float
        Detection value at which the sigmoid reaches 0.5.

    Returns
    -------
    np.ndarray
        Per‑gene weights in [0, alpha].
    """
    # Numerically stable sigmoid
    x = -k * (detection - midpoint)
    x = np.clip(x, -700, 700)  # avoid overflow in exp
    sig = 1.0 / (1.0 + np.exp(x))
    weight = alpha * sig
    return np.clip(weight, 0.0, 1.0)


# ------------------------------------------------------------------
# Main denoising routine
# ------------------------------------------------------------------

def magic_denoise(
    X,
    # Graph‑construction parameters
    knn: int = 20,
    t: int = 8,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # Post‑diffusion processing
    beta_shrink: float = 0.35,
    # Gene‑wise diffusion weighting
    alpha: float = 0.5,
    gamma: float = 1.2,          # kept for backward compatibility
    use_sigmoid: bool = True,
    sigmoid_k: float = 40.0,
    sigmoid_mid: float = 0.08,
    # Feature scaling
    scale_features: bool = True,
    robust_scale: bool = True,
    # Variance‑stabilising transform
    offset: float = 0.0,           # 0 → zero‑aware sqrt, 0.5 → classic Freeman‑Tukey
    # Misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix with an improved MAGIC‑style diffusion
    that (i) respects the Poisson‑norm hard constraint, (ii) reduces MSE by
    (a) a zero‑aware variance‑stabilising transform, (b) a steeper
    detection‑based diffusion weight and (c) stronger shrinkage of tiny
    post‑diffusion values.

    The implementation follows the *reverse‑normalisation* workflow that has
    been shown to give the best Poisson scores: denoising is performed on the
    raw (or sqrt‑transformed) counts **before** log‑normalisation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Arguments forwarded to :class:`graphtools.Graph`.

    beta_shrink : float, default 0.35
        Strength of the post‑processing shrinkage (larger → more compression of
        tiny positive values).

    alpha, gamma, use_sigmoid, sigmoid_k, sigmoid_mid
        Parameters that control the per‑gene diffusion weight.  When
        ``use_sigmoid`` is True the sigmoid formulation is used; otherwise the
        classic power‑law ``alpha * detection**gamma`` is applied for backward
        compatibility.

    scale_features, robust_scale
        If ``True`` per‑gene scaling is performed on the variance‑stabilised
        data.  Robust scaling uses the median‑absolute‑deviation; otherwise a
        simple standard‑deviation scaling is used.

    offset : float, default 0.0
        Offset added inside the sqrt VST.  ``0.0`` makes the transform zero‑aware
        (zero counts stay zero).  ``0.5`` reproduces the classic Freeman‑Tukey
        transform.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts – ready for the
        evaluation functions.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Zero‑aware VST: sqrt(x + offset)
    # ------------------------------------------------------------------
    # offset = 0 → true zeros remain zero
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (robust or classic) in sqrt‑space
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _robust_scale_features(X_sqrt)
        else:
            # classic (standard‑deviation) scaling
            std = np.std(X_sqrt, axis=0)
            gene_scale = np.where(std > 0, std, 1.0)
            X_scaled = X_sqrt / gene_scale
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on the transformed (scaled) data
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # graphtools automatically uses an approximate nearest‑neighbour method
    # when n_pca < n_features; we keep the *approximate* solver for speed.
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
    # 4️⃣  Choose the data matrix for diffusion (full or Nystrom‑approx.)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the data and average over all intermediate steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data_average(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Project back to gene space (inverse Nystrom if needed) and undo scaling
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # Undo the per‑gene scaling performed before graph construction
    diffused_sqrt = diffused_scaled * gene_scale

    # ------------------------------------------------------------------
    # 7️⃣  Adaptive per‑gene diffusion weight
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)          # fraction of cells where gene is detected

    if use_sigmoid:
        weight_gene = _sigmoid_gene_weight(
            detection,
            alpha=alpha,
            k=sigmoid_k,
            midpoint=sigmoid_mid,
        )
    else:
        # classic power‑law weighting (kept for compatibility)
        weight_gene = alpha * np.power(detection, gamma)
        weight_gene = np.clip(weight_gene, 0.0, 1.0)   # safety

    # ------------------------------------------------------------------
    # 8️⃣  Blend raw and diffused sqrt‑values gene‑wise
    # ------------------------------------------------------------------
    # broadcasting works because weight_gene has shape (n_genes,)
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 9️⃣  Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 🔟  Inverse sqrt‑transform + restore original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    # Numerical safety – drop any possible negative values
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink:.4g})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
