# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC‑style denoiser (v4)
# --------------------------------------------------------------
# Allowed imports
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.metrics import mean_squared_error
from sklearn.decomposition import TruncatedSVD

# ------------------------------------------------------------------
# Helper functions (all top‑level, no closures)
# ------------------------------------------------------------------

def _shrink_small_values_masked(X: np.ndarray,
                                beta: float = 0.25,
                                threshold: float = 1.0) -> np.ndarray:
    """
    Compress only small positive entries (≤ threshold) while leaving larger
    ones unchanged.

    For each 0 < x ≤ threshold the transformation  x ↦ x²/(x+β)  is applied.
    Larger values are returned untouched; zeros stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float, default 0.25
        Shrinkage strength – larger → stronger compression.
    threshold : float, default 1.0
        Upper bound for values that are shrunk.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = X.copy()
    mask = (X > 0) & (X <= threshold)
    x = X[mask]
    out[mask] = (x * x) / (x + beta)
    return out


def _diffuse_data_average(data, diff_op, n_iter):
    """
    Apply the diffusion operator ``diff_op`` repeatedly ``n_iter`` times
    and return the *average* of all intermediate states (including the
    original matrix).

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
    Scale each gene by a robust estimate of dispersion (MAD).
    Zero‑variance or near‑zero MAD columns are left unchanged.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes) – usually sqrt‑transformed counts.
    eps : float, default 1e‑12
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
    fraction.

    weight = alpha / (1 + exp(-k * (detection - midpoint)))

    Parameters
    ----------
    detection : np.ndarray
        Fraction of cells with a non‑zero count for each gene (shape n_genes,).
    alpha : float
        Upper bound for the weight (≤1). Controls overall diffusion strength.
    k : float
        Sigmoid steepness. Larger → sharper transition.
    midpoint : float
        Detection value at which the sigmoid is 0.5.

    Returns
    -------
    np.ndarray
        Per‑gene weights in [0, α].
    """
    x = -k * (detection - midpoint)
    x = np.clip(x, -700, 700)          # avoid overflow
    sig = 1.0 / (1.0 + np.exp(x))
    weight = alpha * sig
    return np.clip(weight, 0.0, 1.0)


# ------------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------------

def magic_denoise(
    X,
    knn: int = 30,
    t: int = 8,
    n_pca: int = 80,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.25,
    shrink_threshold: float = 1.0,
    alpha: float = 0.65,
    gamma: float = 1.2,
    use_sigmoid: bool = True,
    sigmoid_k: float = 30.0,
    sigmoid_mid: float = 0.1,
    scale_features: bool = True,
    robust_scale: bool = True,
    offset: float = 0.5,
    use_lowrank: bool = True,
    rank: int = 50,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix with an enhanced MAGIC‑style diffusion.

    The pipeline follows the *reverse‑normalisation* order that gives the best
    Poisson scores, adds a low‑rank post‑diffusion filter and a more faithful
    inverse VST, and compresses only tiny positive values to keep the Poisson
    loss low while improving the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph
        parameters (see ``graphtools.Graph``).

    beta_shrink, shrink_threshold : float
        Controls how aggressively tiny positive values are compressed.

    alpha, gamma, use_sigmoid, sigmoid_k, sigmoid_mid : float / bool
        Controls per‑gene diffusion weights.

    scale_features, robust_scale : bool
        Whether to apply robust per‑gene scaling before graph construction.

    offset : float, default 0.5
        Offset used in the variance‑stabilising sqrt transform
        (Freeman–Tukey / Anscombe). ``sqrt(x + offset)``.

    use_lowrank, rank : bool / int
        If True, a low‑rank reconstruction (TruncatedSVD) of the diffused
        matrix is performed with ``rank`` components.

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already appropriate)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # Store original library sizes (sum of raw counts per cell)
    libsize_raw = X_arr.sum(axis=1)
    # Guard against empty cells (unlikely but safe)
    libsize_raw = np.where(libsize_raw == 0, 1.0, libsize_raw)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising sqrt transform (Freeman–Tukey / Anscombe)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (robust or classic) in sqrt‑space
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _robust_scale_features(X_sqrt)
        else:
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
    # 4️⃣  Data to be diffused (Nystrom‑approx. if requested)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse and average over all intermediate steps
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

    # Undo per‑gene scaling
    diffused_sqrt = diffused_scaled * gene_scale

    # ------------------------------------------------------------------
    # 6b️⃣ Optional low‑rank reconstruction of diffused matrix
    # ------------------------------------------------------------------
    if use_lowrank:
        # TruncatedSVD works directly on dense arrays; it is fast for modest
        # ranks because it uses a randomized algorithm internally.
        n_components = min(rank, diffused_sqrt.shape[1] - 1)
        if n_components > 0:
            if verbose:
                print(f"[magic_denoise] Low‑rank reconstruction (rank={n_components})")
            svd = TruncatedSVD(n_components=n_components, random_state=random_state)
            # Fit on diffused data, then reconstruct
            diffused_sqrt = svd.inverse_transform(svd.fit_transform(diffused_sqrt))
            # Small numerical negative values can appear – clip to zero
            diffused_sqrt = np.maximum(diffused_sqrt, 0.0)

    # ------------------------------------------------------------------
    # 7️⃣  Gene‑wise diffusion weight (sigmoid or power‑law)
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)  # fraction of cells where gene is detected
    if use_sigmoid:
        weight_gene = _sigmoid_gene_weight(
            detection,
            alpha=alpha,
            k=sigmoid_k,
            midpoint=sigmoid_mid,
        )
    else:
        # Classic power‑law weighting (kept for compatibility)
        weight_gene = alpha * np.power(detection, gamma)
        weight_gene = np.clip(weight_gene, 0.0, 1.0)

    # ------------------------------------------------------------------
    # 8️⃣  Blend raw and diffused sqrt‑values gene‑wise
    # ------------------------------------------------------------------
    # broadcasting: weight_gene (n_genes,) → (n_cells, n_genes)
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 9️⃣  Inverse VST: y = (sqrt)² − offset   (ensure non‑negativity)
    # ------------------------------------------------------------------
    blended_raw = blended_sqrt ** 2 - offset
    np.maximum(blended_raw, 0, out=blended_raw)

    # ------------------------------------------------------------------
    # 🔟  Re‑scale each cell back to its original library size
    # ------------------------------------------------------------------
    # Sum of the (still un‑normalised) reconstructed counts per cell
    libsize_blended = blended_raw.sum(axis=1)
    # Avoid division by zero (should not happen for non‑empty cells)
    libsize_blended = np.where(libsize_blended == 0, 1.0, libsize_blended)
    scale_factors = libsize_raw / libsize_blended
    denoised = blended_raw * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional shrinkage of tiny positive values (critical for Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink}, thr={shrink_threshold})")
        denoised = _shrink_small_values_masked(denoised, beta=beta_shrink,
                                               threshold=shrink_threshold)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Return dense array with the same shape as the input
    # ------------------------------------------------------------------
    return denoised
