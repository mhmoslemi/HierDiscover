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
import sklearn.metrics

# ------------------------------------------------------------------
# Helper functions  (all top‑level)
# ------------------------------------------------------------------

def _shrink_small_values(X: np.ndarray, beta: float, thresh: float = 1.0) -> np.ndarray:
    """
    Compress tiny positive entries while leaving large ones untouched.

    For 0 < x ≤ thresh    →  x²/(x+β)
    For   x > thresh      →  x  (unchanged)

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression of
        very small numbers.
    thresh : float, default 1.0
        Upper bound for values that are considered “tiny”.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with compressed small values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = X.copy()
    # only positive entries are candidates for shrinkage
    mask = (X > 0) & (X <= thresh)
    x = X[mask]
    out[mask] = (x * x) / (x + beta)
    # large positives stay unchanged → no bias for abundant genes
    return out


def _robust_scale_features(X: np.ndarray, eps: float = 1e-12):
    """
    Scale each gene by a robust dispersion estimate (MAD).

    Returns the scaled matrix and the per‑gene scaling factors.
    """
    # median and MAD per gene
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)

    scale = mad.copy()
    low = scale < eps
    if np.any(low):
        # fallback to standard deviation when MAD is tiny
        std = np.std(X[:, low], axis=0)
        scale[low] = np.where(std > eps, std, 1.0)

    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _sigmoid_gene_weight(detection: np.ndarray,
                         alpha: float = 0.6,
                         k: float = 30.0,
                         midpoint: float = 0.1) -> np.ndarray:
    """
    Sigmoid‑shaped diffusion weight per gene derived from its detection
    fraction.

    weight = α / (1 + exp(−k·(detection − midpoint)))

    The result is clipped to the interval ``[0, α]``.
    """
    # numerically stable exponent
    x = -k * (detection - midpoint)
    x = np.clip(x, -700, 700)          # avoid overflow in np.exp
    sig = 1.0 / (1.0 + np.exp(x))
    weight = alpha * sig
    return np.clip(weight, 0.0, alpha)


def _diffuse_data_average(data, diff_op, n_iter):
    """
    Apply a row‑stochastic diffusion operator repeatedly and return the
    arithmetic mean of all intermediate states (including the original).

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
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


# ------------------------------------------------------------------
# Main denoising routine
# ------------------------------------------------------------------

def magic_denoise(
    X,
    # Graph / diffusion parameters ------------------------------------------------
    knn: int = 30,
    t: int = 8,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # Feature‑wise preprocessing -------------------------------------------------
    beta_shrink: float = 0.25,
    shrink_thresh: float = 1.0,
    scale_features: bool = True,
    robust_scale: bool = True,
    # Gene‑wise diffusion weighting -----------------------------------------------
    alpha: float = 0.65,
    use_sigmoid: bool = True,
    sigmoid_k: float = 50.0,
    sigmoid_mid: float = 0.02,          # detection fraction where weight = α/2
    detection_cutoff: float = 0.02,     # genes with lower detection get weight 0
    gamma: float = 1.2,                 # used only if use_sigmoid=False
    # Misc ------------------------------------------------------------------------
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    respects the Poisson‑norm constraint.

    The algorithm follows the “reverse‑normalisation” workflow that
    gives the best Poisson scores:

    1.   Variance‑stabilising sqrt transform (Freeman‑Tukey).
    2.   Optional robust per‑gene scaling in sqrt‑space.
    3.   Construction of a k‑NN graph on the scaled data.
    4.   Diffusion (average of ``t`` successive steps).
    5.   Inverse scaling → back to sqrt‑space.
    6.   Gene‑specific blending of raw and diffused values (weights derived
         from detection fractions).
    7.   Library‑size normalisation in sqrt‑space, squaring, and restoration
         of the original library size.
    8.   Optional aggressive shrinkage of very small positive values
         (crucial for a low Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph‑construction and diffusion hyper‑parameters (see graphtools).

    beta_shrink, shrink_thresh
        Parameters of the post‑diffusion shrinkage function.
        ``beta_shrink`` controls the strength of compression,
        ``shrink_thresh`` is the upper bound for values that are considered
        “tiny” and therefore shrunk.

    scale_features, robust_scale
        Whether to apply per‑gene scaling before graph construction,
        and whether to use a MAD‑based robust estimator.

    alpha, use_sigmoid, sigmoid_k, sigmoid_mid, detection_cutoff, gamma
        Gene‑wise diffusion weights.
        * If ``use_sigmoid`` is True, a sigmoid with steepness ``sigmoid_k``
          and midpoint ``sigmoid_mid`` is used.
        * Genes with detection (fraction of cells with >0 counts) below
          ``detection_cutoff`` receive weight 0 (no smoothing, which helps
          the Poisson loss).
        * If ``use_sigmoid`` is False, a classic power‑law
          ``α·detection**γ`` is applied.

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (fractional) count matrix – same shape as the input.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert input to a dense float array (no unnecessary copy)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Freeman‑Tukey (sqrt) variance‑stabilising transform
    # ------------------------------------------------------------------
    offset = 0.5                      # square‑root FT offset
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling in sqrt‑space
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _robust_scale_features(X_sqrt)
        else:
            # classic (non‑robust) scaling by standard deviation
            std = np.std(X_sqrt, axis=0)
            gene_scale = np.where(std > 0, std, 1.0)
            X_scaled = X_sqrt / gene_scale
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Build k‑NN graph on the transformed (scaled) data
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = max(knn * 3, knn + 5)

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
    diff_op = graph.diff_op                     # row‑stochastic matrix

    # ------------------------------------------------------------------
    # 4️⃣  Choose data matrix for diffusion (exact or Nyström)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                    # low‑rank embedding
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse (average over all intermediate states)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data_average(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Project back to gene space (inverse Nyström if needed) &
    #     undo the per‑gene scaling
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)
    diffused_sqrt = diffused_scaled * gene_scale   # undo scaling

    # ------------------------------------------------------------------
    # 7️⃣  Compute per‑gene detection fractions
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)           # shape (n_genes,)

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise diffusion weights
    # ------------------------------------------------------------------
    if use_sigmoid:
        weight_gene = _sigmoid_gene_weight(
            detection,
            alpha=alpha,
            k=sigmoid_k,
            midpoint=sigmoid_mid,
        )
    else:
        weight_gene = alpha * np.power(detection, gamma)
        weight_gene = np.clip(weight_gene, 0.0, 1.0)

    # Enforce hard cutoff for extremely sparse genes (helps Poisson loss)
    if detection_cutoff is not None:
        weight_gene = np.where(detection >= detection_cutoff, weight_gene, 0.0)

    # ------------------------------------------------------------------
    # 9️⃣  Blend raw and diffused sqrt‑values gene‑wise
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 🔟  Library‑size normalisation in sqrt‑space (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt‑transform & restore original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)       # safety guard

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional aggressive shrinkage of tiny positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] Shrink tiny values: beta={beta_shrink:.4g}, thresh={shrink_thresh}")
        denoised = _shrink_small_values(denoised, beta_shrink, thresh=shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Return dense array with the same shape as the input
    # ------------------------------------------------------------------
    return denoised
