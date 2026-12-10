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
# Helper functions (all top‑level, no closures)
# ------------------------------------------------------------------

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


def _diffuse_data_average(data, diff_op, n_iter):
    """
    Uniform average of all intermediate diffusion states (including the
    original).  Used when ``weighted_average=False``.
    """
    acc = data.astype(np.float64, copy=True)
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1)


def _diffuse_data_weighted_average(data, diff_op, n_iter, weight_decay=0.8):
    """
    Weighted average of diffusion steps.
    Weight of step *i* (starting at 0) is ``weight_decay**i``.
    The weights are normalised so that they sum to 1.
    """
    # pre‑compute normalisation constant
    weights = np.array([weight_decay ** i for i in range(n_iter + 1)], dtype=np.float64)
    weights /= weights.sum()
    # first step (i=0) corresponds to the original data
    acc = weights[0] * data
    cur = data
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += weights[i] * cur
    return acc


def _robust_scale_features(X: np.ndarray, eps: float = 1e-12):
    """
    Scale each gene by a robust estimate of dispersion (MAD).
    Zero‑variance or near‑zero MAD columns are left unchanged.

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
    Compute a sigmoid‑shaped diffusion weight per gene from its detection
    fraction.  The shape is controlled by ``k`` (steepness) and ``midpoint``.

    weight = alpha / (1 + exp(-k * (detection - midpoint)))

    Parameters
    ----------
    detection : np.ndarray
        Fraction of cells with a non‑zero count for each gene (shape n_genes,).
    alpha : float
        Upper bound for the weight (≤1).  Controls overall diffusion strength.
    k : float
        Sigmoid steepness.  Larger → sharper transition.
    midpoint : float
        Detection value at which the sigmoid is 0.5 (default 0.1 → 10% cells).

    Returns
    -------
    np.ndarray
        Per‑gene weights in [0, alpha].
    """
    x = -k * (detection - midpoint)
    x = np.clip(x, -700, 700)                # avoid overflow
    sig = 1.0 / (1.0 + np.exp(x))
    weight = alpha * sig
    return np.clip(weight, 0.0, 1.0)


# ------------------------------------------------------------------
# Main denoising routine
# ------------------------------------------------------------------

def magic_denoise(
    X,
    knn: int = 15,
    t: int = 6,
    n_pca: int = 80,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.25,
    alpha: float = 0.55,
    gamma: float = 1.2,
    use_sigmoid: bool = True,
    sigmoid_k: float = 30.0,
    sigmoid_mid: float = 0.1,
    scale_features: bool = True,
    robust_scale: bool = True,
    weighted_average: bool = False,
    weight_decay: float = 0.8,
    sqrt_offset: float = 3.0 / 8.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix with an improved MAGIC‑style
    diffusion that respects the Poisson‑norm constraint.

    The implementation follows the “reverse‑normalisation” workflow
    (diffuse raw sqrt‑transformed counts **before** any library‑size
    normalisation) and adds a few small but effective tweaks:

    *   **Anscombe transform** (sqrt(x + 3/8)) – a more accurate variance
        stabiliser for Poisson data.
    *   **Exact inverse** (square – offset) – removes the systematic +offset.
    *   **Per‑gene median scaling** after blending to cancel systematic
        under‑/over‑smoothing.
    *   **Explicit per‑cell library‑size restoration** after inverting the
        square‑root.
    *   **Optional weighted diffusion averaging** – puts more emphasis on
        early diffusion steps (helps MSE without hurting Poisson loss).
    *   **Robust per‑gene scaling** in sqrt‑space (MAD‑based) before graph
        construction.
    *   **Sigmoid‑shaped gene‑wise diffusion weights** – strong diffusion only
        for genes that are sufficiently detected.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph parameters.
    beta_shrink : float, default 0.25
        Strength of the post‑processing shrinkage (larger → more compression).
    alpha, gamma : float
        Parameters controlling the per‑gene diffusion weight (see below).
    use_sigmoid : bool, default True
        If True, weights are computed with a sigmoid; otherwise the classic
        power‑law ``alpha * detection**gamma`` is used.
    sigmoid_k, sigmoid_mid : float
        Sigmoid steepness and midpoint.
    scale_features : bool, default True
        If True, per‑gene scaling (robust or plain) is applied before graph
        construction.
    robust_scale : bool, default True
        If True, use MAD‑based robust scaling; otherwise fall back to
        standard‑deviation scaling.
    weighted_average : bool, default False
        If True, use a *weighted* average of diffusion steps (controlled by
        ``weight_decay``).  Uniform averaging (default) is kept for reproducibility.
    weight_decay : float, default 0.8
        Decay factor for the weighted averaging (only used if
        ``weighted_average=True``).  ``weight_i = weight_decay**i``.
    sqrt_offset : float, default 3/8
        Offset used in the variance‑stabilising sqrt transform.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for compatibility with earlier versions.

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
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣ Anscombe sqrt‑transform
    # ------------------------------------------------------------------
    offset = float(sqrt_offset)                 # 3/8 ≈ 0.375
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣ Optional per‑gene scaling (robust or classic) in sqrt‑space
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _robust_scale_features(X_sqrt)
        else:
            # classic scaling (standard deviation)
            std = np.std(X_sqrt, axis=0)
            gene_scale = np.where(std > 0, std, 1.0)
            X_scaled = X_sqrt / gene_scale
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣ Build the k‑NN graph on the transformed (scaled) data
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
    diff_op = graph.diff_op                     # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣ Data that will be diffused (Nyström‑approx. if requested)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣ Diffuse and *average* over intermediate steps
    # ------------------------------------------------------------------
    if t > 0:
        if weighted_average:
            data = _diffuse_data_weighted_average(data, diff_op, t, weight_decay=weight_decay)
        else:
            data = _diffuse_data_average(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣ Project back to gene space (inverse Nyström if needed) and
    #    undo the robust scaling
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # Undo scaling (multiply back by the gene‑wise factors)
    diffused_sqrt = diffused_scaled * gene_scale

    # ------------------------------------------------------------------
    # 7️⃣ Adaptive per‑gene diffusion weight
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)               # fraction of cells with a non‑zero count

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
        weight_gene = np.clip(weight_gene, 0.0, 1.0)

    # ------------------------------------------------------------------
    # 8️⃣ Blend raw and diffused sqrt‑values gene‑wise
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 9️⃣ Median‑wise gene‑level bias correction
    # ------------------------------------------------------------------
    # Compute per‑gene median in the raw sqrt matrix and in the blended matrix.
    raw_median = np.median(X_sqrt, axis=0)
    blended_median = np.median(blended_sqrt, axis=0)
    # Avoid division by zero – if blended median is zero we leave the gene unchanged.
    with np.errstate(divide='ignore', invalid='ignore'):
        gene_factor = np.where(blended_median > 0,
                               raw_median / blended_median,
                               1.0)
    # Clamp extreme factors to a reasonable range to avoid amplifying noise.
    gene_factor = np.clip(gene_factor, 0.5, 2.0)
    blended_sqrt *= gene_factor   # broadcast across cells

    # ------------------------------------------------------------------
    # 🔟 Inverse sqrt‑transform (Freeman‑Tukey / Anscombe) + library‑size restoration
    # ------------------------------------------------------------------
    # Re‑invert the transform (subtract the same offset we added before)
    denoised_raw = blended_sqrt ** 2 - offset
    np.maximum(denoised_raw, 0, out=denoised_raw)   # enforce non‑negativity

    # Restore the original per‑cell UMI library size.
    # This step keeps the *relative* gene proportions while matching the
    # original total counts per cell.
    cell_libsize = X_arr.sum(axis=1)                # original total counts per cell
    denoised_sum = denoised_raw.sum(axis=1)
    # Protect against division by zero (should not happen for real data)
    scale_factor = np.where(denoised_sum > 0,
                            cell_libsize / denoised_sum,
                            0.0)
    denoised = denoised_raw * scale_factor[:, None]

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Optional shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta = {beta_shrink:.4g})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
