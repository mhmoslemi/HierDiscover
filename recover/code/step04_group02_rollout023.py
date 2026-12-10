# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (v3)
# --------------------------------------------------------------
#   – weighted diffusion averaging
#   – slightly stronger adaptive blending
#   – clipping of negative diffusion values
#   – optional stronger shrinkage of tiny positives
#
#   The function signature matches the specification:
#   def magic_denoise(X, **kwargs): ...
#
# --------------------------------------------------------------

import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
import sklearn.metrics
import warnings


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
    Zero‑variance columns are left unchanged (scale = 1).

    Returns the scaled matrix and the vector of scaling factors.
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_weighted_average(data, diff_op, n_iter, decay=0.95):
    """
    Apply the diffusion operator repeatedly and return a *weighted* average
    of all intermediate states (including the original).  The weight of
    step ``i`` equals ``decay**i``.  ``decay`` should be in (0, 1]; lower
    values give more emphasis to early (less‑smoothed) steps.

    Parameters
    ----------
    data : np.ndarray  (cells × features)
        Matrix to be diffused.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
    n_iter : int
        Number of diffusion steps (``t`` in the original MAGIC paper).
    decay : float, default 0.95
        Exponential decay factor for the averaging weights.

    Returns
    -------
    np.ndarray
        Weighted‑average diffused matrix (dense).
    """
    if n_iter <= 0:
        return data.astype(np.float64, copy=True)

    cur = data.astype(np.float64, copy=True)
    # weight for the original (step 0) is 1.0
    weight = 1.0
    weighted_sum = cur * weight
    total_weight = weight

    for _ in range(1, n_iter + 1):
        cur = diff_op.dot(cur)          # one diffusion step
        weight *= decay                 # exponential decay
        weighted_sum += weight * cur
        total_weight += weight

    return weighted_sum / total_weight


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 8,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.9,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.20,
    alpha: float = 0.6,
    gamma: float = 0.9,
    avg_decay: float = 0.95,
    scale_features: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using an improved MAGIC‑style
    diffusion with reverse normalisation and adaptive gene‑wise blending.

    The pipeline (default parameters are tuned for the PBMC benchmark) is:

    1️⃣  Freeman–Tukey variance‑stabilising transform ``sqrt(x + ½)``.
    2️⃣  Optional per‑gene scaling to unit variance.
    3️⃣  Build a k‑NN graph on the transformed data.
    4️⃣  Diffuse the (optionally Nystrom‑approximated) data and **weighted**
        average over all intermediate diffusion steps (exponential decay).
    5️⃣  Undo the gene‑wise scaling.
    6️⃣  Clip negative diffusion values (they can appear after inverse‑transform).
    7️⃣  Compute a per‑gene diffusion weight:
           ``w_g = α · (detect_g)^{γ}`` where ``detect_g`` is the fraction
           of cells with a non‑zero count for gene *g*.
    8️⃣  Blend raw and diffused sqrt‑values gene‑wise using ``w_g``.
    9️⃣  Library‑size normalise the blend (rows → sum = 1) while retaining the
        √‑library size.
    🔟  Inverse √‑transform + restore original library size.
    1️⃣1️⃣ Optional shrinkage of tiny positive values (helps the Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph
        parameters passed to :class:`graphtools.Graph`.

    beta_shrink : float, default 0.20
        Strength of the post‑processing shrinkage (set to 0 to disable).

    alpha : float, default 0.6
        Upper bound for the per‑gene diffusion weight (0 → no diffusion,
        1 → full diffusion for perfectly detected genes).

    gamma : float, default 0.9
        Exponent shaping the dependence of the weight on gene detection.
        ``γ>1`` makes the weight rise more steeply for well‑detected genes,
        ``γ<1`` makes it flatter.

    avg_decay : float, default 0.95
        Exponential decay factor used for the *weighted* averaging of the
        diffusion steps.  Values close to 1 give a flatter average,
        smaller values put more emphasis on early (less‑smoothed) steps.

    scale_features : bool, default True
        If True, each gene is scaled to unit variance in the √‑space
        before graph construction.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣ Freeman–Tukey variance‑stabilising transform
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣ Optional per‑gene scaling (unit variance) in sqrt‑space
    # ------------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣ Build the k‑NN graph on the (scaled) data
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # graphtools.Graph will internally centre/scale the data if n_pca is set.
    # We pass n_pca only when the feature dimension exceeds the requested value.
    pca_arg = n_pca if X_scaled.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_scaled,
        n_pca=pca_arg,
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
    # 4️⃣ Prepare the data matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu               # Nystrom‑projected data
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣ Diffuse and *weighted* average over all intermediate steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(data, diff_op, t, decay=avg_decay)
        # data now has shape (cells, features) and is dense
    # else keep the original matrix (no diffusion)

    # ------------------------------------------------------------------
    # 6️⃣ Project back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣ Undo gene‑wise scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale   # broadcast over columns
    # ------------------------------------------------------------------
    # 8️⃣ Clip possible negative values introduced by the inverse transform
    # ------------------------------------------------------------------
    np.maximum(diffused_sqrt, 0, out=diffused_sqrt)

    # ------------------------------------------------------------------
    # 9️⃣ Compute per‑gene detection fractions and adaptive weights
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)          # shape (n_genes,)
    # safeguard the hyper‑parameters
    alpha = float(alpha)
    alpha = np.clip(alpha, 0.0, 1.0)
    gamma = float(gamma)
    gamma = max(gamma, 1e-6)                      # avoid zero or negative exponent

    weight_gene = alpha * np.power(detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # ensures a proper convex blend

    # ------------------------------------------------------------------
    # 🔟 Blend raw and diffused sqrt‑values gene‑wise
    # ------------------------------------------------------------------
    # broadcasting weight_gene (genes,) over rows (cells)
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Library‑size normalisation (rows → sum = 1) – keep √‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Inverse √‑transform + restore original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)  # enforce non‑negativity

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Optional shrinkage of tiny positive values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (beta = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
