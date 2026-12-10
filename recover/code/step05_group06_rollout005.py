# --------------------------------------------------------------
#  MAGIC‑style denoiser – improved version (v4)
# --------------------------------------------------------------
# Imports – allowed libraries only
import numpy as np
import scipy.sparse as sp
import sklearn.metrics
import scprep
import scprep.utils
import scprep.normalize
import graphtools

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
        # fallback to standard deviation on the problematic columns
        std = np.std(X[:, low], axis=0)
        scale[low] = np.where(std > eps, std, 1.0)

    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _sigmoid_gene_weight(detection: np.ndarray,
                         alpha: float = 0.7,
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
        Detection value at which the sigmoid is 0.5 (default 0.1 → 10 % cells).

    Returns
    -------
    np.ndarray
        Per‑gene weights in [0, alpha].
    """
    x = -k * (detection - midpoint)
    x = np.clip(x, -700, 700)          # avoid overflow
    sig = 1.0 / (1.0 + np.exp(x))      # stable sigmoid
    weight = alpha * sig
    return np.clip(weight, 0.0, 1.0)


# ------------------------------------------------------------------
# Main denoising routine
# ------------------------------------------------------------------

def magic_denoise(
    X,
    knn: int = 30,
    t: int = 10,
    n_pca: int = 80,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.20,
    alpha: float = 0.70,
    gamma: float = 1.2,
    use_sigmoid: bool = True,
    sigmoid_k: float = 30.0,
    sigmoid_mid: float = 0.1,
    scale_features: bool = True,
    robust_scale: bool = True,
    eps_zero: float = 0.5,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix with an improved MAGIC‑style diffusion
    that respects the Poisson‑norm constraint while targeting a lower MSE.

    The workflow is:
      1️⃣  Variance‑stabilising sqrt‑transform (Freeman‑Tukey)
      2️⃣  Optional robust per‑gene scaling
      3️⃣  k‑NN graph construction (graphtools)
      4️⃣  Diffusion (average of t intermediate steps)
      5️⃣  Undo scaling → diffused sqrt‑values
      6️⃣  Gene‑wise blending of raw & diffused values (sigmoid weights)
      7️⃣  Library‑size normalisation in sqrt‑space
      8️⃣  Inverse sqrt‑transform back to count‑space
      9️⃣  Global β‑shrink & hard zero‑threshold (crucial for Poisson loss)

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph parameters.
    beta_shrink : float, default 0.20
        Strength of the post‑processing shrinkage (larger → more compression of tiny values).
    alpha : float, default 0.70
        Upper bound for per‑gene diffusion weight (0 → no diffusion, 1 → full diffusion for highly detected genes).
    gamma : float, default 1.2
        Exponent for the legacy power‑law weighting (used only when ``use_sigmoid=False``).
    use_sigmoid : bool, default True
        If True, compute gene weights with a sigmoid; otherwise use the classic power law.
    sigmoid_k : float, default 30.0
        Steepness of the sigmoid weight curve.
    sigmoid_mid : float, default 0.1
        Detection fraction where the sigmoid reaches 0.5.
    scale_features : bool, default True
        If True, per‑gene scaling (robust or classic) is applied before graph construction.
    robust_scale : bool, default True
        Use MAD‑based robust scaling when ``scale_features=True``.
    eps_zero : float, default 0.5
        Values < ``eps_zero`` after the inverse sqrt‑transform are forced to zero.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Convert input to dense float array (no extra copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣ Freeman–Tukey (sqrt) variance‑stabilising transform
    #    sqrt(x + ½)
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣ Optional per‑gene scaling (robust or classic) in sqrt‑space
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _robust_scale_features(X_sqrt)
        else:
            # classic scaling based on standard deviation
            std = np.std(X_sqrt, axis=0)
            gene_scale = np.where(std > 0, std, 1.0)
            X_scaled = X_sqrt / gene_scale
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣ Build the k‑NN graph on the transformed (scaled) data
    # ------------------------------------------------------------------
    n_cells, n_genes = X_scaled.shape
    if knn_max is None:
        knn_max = max(knn * 3, knn + 1)

    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op          # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣ Data that will be diffused (use approximate Nystrom if requested)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu          # low‑rank representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣ Diffuse and average over all intermediate steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data_average(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣ Project back to gene space (inverse Nystrom if needed) and undo scaling
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # Undo the per‑gene scaling performed prior to graph construction
    diffused_sqrt = diffused_scaled * gene_scale

    # ------------------------------------------------------------------
    # 7️⃣ Adaptive per‑gene diffusion weight
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)       # fraction of cells with >0 count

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
    # `weight_gene` has shape (n_genes,) – broadcast over cells
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 9️⃣ Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 🔟 Inverse sqrt‑transform + restore original library size (in sqrt space)
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)   # safety

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Optional shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] Applying β‑shrink (beta={beta_shrink:.4g})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Hard zero‑threshold – eliminates residual low‑count noise
    # ------------------------------------------------------------------
    if eps_zero > 0.0:
        if verbose:
            print(f"[magic_denoise] Applying hard-zero threshold (eps={eps_zero:.4g})")
        denoised[denoised < eps_zero] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
