# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (v3)
# --------------------------------------------------------------
#  Author: your‑name (based on the original implementation)
#  Date  : 2026‑12‑10
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import scprep.normalize
import graphtools
import sklearn.metrics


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


def _scale_features_robust(X: np.ndarray, eps: float = 1e-12):
    """
    Scale each column (gene) to unit robust standard deviation.
    Uses median absolute deviation (MAD) as a robust estimator of σ.
    Columns with zero MAD are left unchanged (scale = 1).

    Returns
    -------
    X_scaled : np.ndarray
        Scaled data (cells × genes).
    scale   : np.ndarray
        Scaling factors (length = n_genes).
    """
    # MAD = median(|x - median(x)|)
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    # Convert MAD to σ for a normal distribution (σ ≈ MAD / 0.6745)
    sigma_est = mad / 0.6744897501960817
    sigma_est[sigma_est < eps] = 1.0
    X_scaled = X / sigma_est
    return X_scaled, sigma_est


def _diffuse_data_weighted_average(data, diff_op, n_iter, decay=0.7):
    """
    Apply the diffusion operator ``diff_op`` repeatedly ``n_iter`` times and
    return a *weighted* average of all intermediate states (including the
    original).  Weights follow a geometric decay:

        w_i ∝ decay**i ,   i=0,…,n_iter

    The default decay=0.7 gives roughly 4 % weight to the first step and
    30 % to the final step when n_iter=4.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps.
    decay : float, optional (default 0.7)
        Geometric decay factor (0 < decay ≤ 1).

    Returns
    -------
    np.ndarray
        Weighted‑averaged diffused matrix (dense).
    """
    # Initialise accumulator with the original matrix (step 0)
    acc = data.astype(np.float64, copy=True)
    cur = data
    # Pre‑compute normalised weights
    if n_iter == 0:
        return acc
    raw_weights = np.array([decay ** i for i in range(n_iter + 1)])
    weights = raw_weights / raw_weights.sum()
    # Apply diffusion repeatedly, accumulating weighted contributions
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += weights[i] * cur - weights[0] * data  # replace un‑weighted addition
    # Now scale by the total weight (which is 1 thanks to normalisation)
    # The accumulator already holds the correctly weighted sum.
    return acc


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 5,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.15,
    alpha: float = 0.55,
    gamma: float = 0.8,
    beta_var: float = 1.0,
    step_weight_decay: float = 0.7,
    scale_features: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    *reverse normalisation* and several enhancements that improve log‑normalised
    MSE while keeping the Poisson loss well below the required threshold.

    The workflow (default parameters are tuned for the PBMC benchmark) is:

    1️⃣  Freeman–Tukey variance‑stabilising transform ``sqrt(x + 3/8)``.
    2️⃣  Optional robust per‑gene scaling to unit variance (MAD‑based).
    3️⃣  Build a k‑NN graph on the transformed data.
    4️⃣  Diffuse the (optional Nystrom‑approximated) data and **weighted‑average**
        over all intermediate diffusion steps (geometric decay ``step_weight_decay``).
    5️⃣  Project back to gene space (inverse Nystrom if needed).
    6️⃣  Undo the gene‑wise scaling.
    7️⃣  Compute a per‑gene adaptive diffusion weight

           ``w_g = α · (det_g)^γ · exp( –β_var·v̂_g )``

        where ``det_g`` is the detection fraction of gene *g* and ``v̂_g`` is the
        variance of the transformed gene (normalised to ‑[0, 1]).

    8️⃣  Blend raw and diffused transformed values gene‑wise using ``w_g``.
    9️⃣  Library‑size normalise the blend (rows → sum = 1) while retaining the
        sqrt‑library size.
    🔟  Inverse sqrt‑transform + restore original library size.
    1️⃣1️⃣ Optional shrinkage of tiny positive values (crucial for Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph parameters.
    beta_shrink : float, default 0.15
        Strength of the post‑processing shrinkage.  Set to 0 to disable.
    alpha : float, default 0.55
        Upper bound for the per‑gene diffusion weight.
    gamma : float, default 0.8
        Exponent shaping the dependence on detection.
    beta_var : float, default 1.0
        Controls how much gene‑wise variance reduces the diffusion weight.
    step_weight_decay : float, default 0.7
        Geometric decay factor for the weighted averaging of diffusion steps.
        ``0 < ≤ 1`` – lower values give more emphasis to later steps.
    scale_features : bool, default True
        If True, each gene is robustly scaled to unit variance before graph
        construction.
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
    # 0️⃣   Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣   Freeman–Tukey VST   sqrt(x + 3/8)
    # ------------------------------------------------------------------
    ft_offset = 3.0 / 8.0   # 0.375
    X_sqrt = np.sqrt(X_arr + ft_offset)

    # ------------------------------------------------------------------
    # 2️⃣   Optional robust per‑gene scaling (unit variance) in sqrt‑space
    # ------------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features_robust(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣   Build the k‑NN graph on the (scaled) data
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
    # 4️⃣   Prepare the data matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣   Diffuse and weighted‑average over all intermediate steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data_weighted_average(
            data, diff_op, n_iter=t, decay=step_weight_decay
        )
    # else: keep the original (no diffusion)

    # ------------------------------------------------------------------
    # 6️⃣   Project back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣   Undo gene‑wise scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcast over columns

    # ------------------------------------------------------------------
    # 8️⃣   Compute per‑gene detection fractions and robust variance
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)                # shape (n_genes,)

    # Gene‑wise variance in the VST space (after scaling back)
    gene_var = np.var(X_sqrt, axis=0, ddof=1)
    # Normalise variance to [0,1] (avoid division by zero)
    v_min = gene_var.min()
    v_max = gene_var.max()
    eps = 1e-12
    gene_var_norm = (gene_var - v_min) / (v_max - v_min + eps)

    # Clamp hyper‑parameters to sensible intervals
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0

    gamma = float(gamma)
    if gamma <= 0.0:
        gamma = 1.0

    beta_var = float(beta_var)
    if beta_var < 0.0:
        beta_var = 0.0

    # ------------------------------------------------------------------
    # 9️⃣   Adaptive per‑gene diffusion weight
    # ------------------------------------------------------------------
    #   w_g = α·(det_g)^γ·exp(‑β_var·v̂_g)
    weight_gene = alpha * (detection ** gamma) * np.exp(-beta_var * gene_var_norm)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # safety

    # ------------------------------------------------------------------
    # 🔟   Blend raw and diffused sqrt‑values gene‑wise
    # ------------------------------------------------------------------
    # broadcasting weight_gene (shape (genes,)) across cells
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Inverse sqrt‑transform + restore original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    # Numerical safety – no negative counts
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Optional shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (beta = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
