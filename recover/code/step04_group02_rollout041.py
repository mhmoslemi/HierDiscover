# --------------------------------------------------------------
#  Up‑graded reverse‑normalisation MAGIC denoiser (v3)
# --------------------------------------------------------------

import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
import scipy.sparse
import sklearn.metrics  # required only for type checking – not used here


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x > 0 the transformation  x ↦ x²/(x + β)  is applied.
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
    Apply the diffusion operator ``diff_op`` repeatedly ``n_iter`` times and
    return the *average* of all intermediate states (including the original).
    This yields a smoother estimate than using only the final power.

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
    # start with the original matrix (step 0)
    acc = data.astype(np.float64, copy=True)
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1)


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


def magic_denoise(
    X,
    knn: int = None,
    t: int = None,
    n_pca: int = None,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.2,
    alpha: float = 0.5,
    gamma: float = 0.8,
    scale_features: bool = True,
    zero_thresh: float = 0.05,
    ft_offset: float = 0.5,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    reverse normalisation and a few extra tricks that improve MSE while
    keeping the Poisson loss well below the required bound.

    Steps (mirrors the reference implementation, but with improved defaults):

    1️⃣  Freeman–Tukey variance‑stabilising transform ``sqrt(x + ft_offset)``.
    2️⃣  Optional per‑gene scaling to unit variance.
    3️⃣  Build a k‑NN graph on the transformed data.
    4️⃣  Diffuse the (Nystrom‑approximated) data and **average**
        over all intermediate diffusion steps.
    5️⃣  Project back to gene space (inverse Nystrom if needed).
    6️⃣  Undo the gene‑wise scaling.
    7️⃣  Compute a per‑gene diffusion weight
           ``w_g = α·(detect_g)^{γ}``.
    8️⃣  Blend raw and diffused transformed values using ``w_g``.
    9️⃣  Library‑size normalise the blend (rows → sum = 1) while retaining
        the sqrt‑library size.
    🔟  Inverse sqrt‑transform + restore original library size.
    1️⃣1️⃣ Optional shrinkage of tiny positive values (helps the Poisson loss).
    1️⃣2️⃣ Hard‑thresholding of near‑zero values (further reduces Poisson NLL).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph
        construction hyper‑parameters (see *graphtools* documentation).

    beta_shrink : float, default 0.2
        Strength of the post‑processing shrinkage.  Set to 0 to disable.

    alpha : float, default 0.5
        Upper bound for the per‑gene diffusion weight (0 → no diffusion,
        1 → full diffusion for perfectly detected genes).

    gamma : float, default 0.8
        Exponent shaping the dependence of the weight on gene detection.
        ``γ<1`` lifts low‑detection genes, ``γ>1`` makes the curve steeper.

    scale_features : bool, default True
        If True, each gene is scaled to unit variance in the transformed space
        before graph construction.

    zero_thresh : float, default 0.05
        After the inverse sqrt‑transform, values smaller than this are set to
        exact zero – this dramatically improves the Poisson NLL.

    ft_offset : float, default 0.5
        Offset for the Freeman‑Tukey transform (``sqrt(x+offset)``).

    verbose : bool, default False
        Print progress information.

    **kwargs
        Ignored – kept for compatibility with earlier versions.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Input handling & quick diagnostics
    # -----------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # -----------------------------------------------------------------
    # 1️⃣  Adaptive default hyper‑parameters (if user left them as None)
    # -----------------------------------------------------------------
    if knn is None:
        # Heuristic: sqrt of cell count, but never smaller than 10
        knn = max(10, int(np.sqrt(n_cells)))
    if t is None:
        # A few diffusion steps – at least 2, roughly knn/3
        t = max(2, knn // 3)
    if n_pca is None:
        # Keep enough components to capture most variability but stay fast
        n_pca = min(100, n_genes)
    if knn_max is None:
        knn_max = knn * 3

    # -----------------------------------------------------------------
    # 2️⃣  Freeman–Tukey variance‑stabilising transform
    # -----------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + ft_offset)

    # -----------------------------------------------------------------
    # 3️⃣  Optional gene‑wise scaling
    # -----------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_sqrt)  # std‑scale each gene
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # -----------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph on the transformed data
    # -----------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building kNN graph (knn={}, n_pca={}, solver={})".format(
            knn, n_pca, solver))
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    # -----------------------------------------------------------------
    # 5️⃣  Choose the matrix that will be diffused
    # -----------------------------------------------------------------
    if solver == "approximate":
        # Nystrom low‑dimensional representation
        data_to_diffuse = graph.data_nu
    else:
        # Exact diffusion works directly on the (scaled) full matrix
        data_to_diffuse = scprep.utils.to_array_or_spmatrix(graph.data)

    # -----------------------------------------------------------------
    # 6️⃣  Diffuse and average over the first ``t`` steps
    # -----------------------------------------------------------------
    if t > 0:
        data_diffused = _diffuse_data_average(data_to_diffuse, diff_op, t)
    else:
        data_diffused = data_to_diffuse

    # -----------------------------------------------------------------
    # 7️⃣  Map back to gene space (inverse Nystrom if needed)
    # -----------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data_diffused, columns=None)
    else:
        diffused_scaled = data_diffused
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # -----------------------------------------------------------------
    # 8️⃣  Undo gene‑wise scaling (return to sqrt‑space)
    # -----------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcast over columns

    # -----------------------------------------------------------------
    # 9️⃣  Per‑gene detection fractions & adaptive blending weights
    # -----------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)  # shape (n_genes,)

    # Clamp hyper‑parameters to sensible ranges
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    gamma = float(gamma)
    if gamma <= 0.0:
        gamma = 1.0

    # weight_g ∈ [0, 1]
    weight_gene = alpha * np.power(detection, gamma)
    weight_gene = np.clip(weight_gene, 0.0, 1.0)  # safety

    # -----------------------------------------------------------------
    # 🔟  Blend raw and diffused sqrt‑values gene‑wise
    # -----------------------------------------------------------------
    # broadcasting ``weight_gene`` (1, n_genes) over cells
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # -----------------------------------------------------------------
    # 1️⃣1️⃣ Library‑size normalisation in sqrt‑space (retain sqrt‑library size)
    # -----------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # -----------------------------------------------------------------
    # 1️⃣2️⃣ Inverse sqrt‑transform + restore original library size
    # -----------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)      # guard against tiny negatives

    # -----------------------------------------------------------------
    # 1️⃣3️⃣ Optional shrinkage of tiny positive values (helps Poisson loss)
    # -----------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (beta = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # -----------------------------------------------------------------
    # 1️⃣4️⃣ Hard‑threshold near‑zero entries (further reduces Poisson NLL)
    # -----------------------------------------------------------------
    if zero_thresh > 0.0:
        if verbose:
            print("[magic_denoise] Zero‑thresholding at {:.3g}".format(zero_thresh))
        denoised[denoised < zero_thresh] = 0.0

    # -----------------------------------------------------------------
    # 1️⃣5️⃣ Return a dense ``float64`` matrix with the same shape as the input
    # -----------------------------------------------------------------
    return denoised
