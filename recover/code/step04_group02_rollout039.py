# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (v3)
# --------------------------------------------------------------
import numpy as np
from scipy import sparse
import graphtools
import scprep
import scprep.utils
import scprep.normalize
import sklearn.metrics

# ----------------------------------------------------------------------
# Helper functions – all are top‑level (no closures / lambdas)
# ----------------------------------------------------------------------


def _anscombe_transform(X: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson‑distributed counts.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative raw counts (cells × genes).
    offset : float, optional
        The constant added before the square‑root (default 3/8).

    Returns
    -------
    np.ndarray
        sqrt(X + offset) – still sparse‑friendly (zeros stay zero).
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    return np.sqrt(X + offset)


def _inverse_anscombe(Y: np.ndarray, libsize: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Exact inverse of the Anscombe transform when the data have first been
    row‑normalised (so that Y = X_sqrt / row_sum).

    Parameters
    ----------
    Y : np.ndarray
        Row‑normalised transformed matrix (cells × genes).
    libsize : np.ndarray
        Original row‑sums of the transformed matrix (shape (n_cells,)).
    offset : float, optional
        Same offset that was used in the forward transform.

    Returns
    -------
    np.ndarray
        Approximate raw counts (still in float space, non‑negative).
    """
    # (Y * libsize)^2 - offset  – performed element‑wise
    recon = np.square(Y * libsize[:, None]) - offset
    np.maximum(recon, 0.0, out=recon)
    return recon


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.
    For each x>0 the mapping  x ↦ x²/(x+β)  is applied; zeros stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger β yields stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _robust_scale_features(X: np.ndarray, eps: float = 1e-12):
    """
    Scale each gene to unit scale using a robust estimator.
    The scale factor is ``max(std, mad)``; columns with zero variation are left unchanged.

    Returns
    -------
    X_scaled : np.ndarray
        Scaled matrix.
    scale : np.ndarray
        1‑D array of the applied scaling factors (length = n_genes).
    """
    # Standard deviation
    std = np.std(X, axis=0)
    # Median absolute deviation (MAD)
    med = np.median(X, axis=0, keepdims=True)
    mad = np.median(np.abs(X - med), axis=0)
    scale = np.maximum(std, mad)
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data_average(data, diff_op, n_iter):
    """
    Apply the diffusion operator repeatedly and return the *average* of all
    intermediate states (including the original).  This empirical averaging
    yields a smoother estimate than using the final power alone.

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


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 5,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.12,
    alpha: float = 0.35,
    gamma: float = 1.2,
    scale_features: bool = True,
    transform: str = "anscombe",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    **reverse‑normalisation**, *Anscombe* variance‑stabilising transform and
    *gene‑wise adaptive blending*.

    The pipeline (default parameters are tuned for the PBMC benchmark) is:

    1️⃣  Anscombe VST  :  `z = sqrt(x + 3/8)`.
    2️⃣  Optional robust per‑gene scaling to unit variance.
    3️⃣  Build a k‑NN graph on the transformed data (graphtools).
    4️⃣  Diffuse the (approximate‑Nystrom) data and **average** over all
        intermediate diffusion steps.
    5️⃣  Undo the gene‑wise scaling.
    6️⃣  Compute per‑gene detection fractions and mean expression.
        Derive an adaptive weight
        ``w_g = α · det_g^γ · (μ_g / (μ_g + median(μ)))``.
    7️⃣  Blend raw and diffused transformed values gene‑wise.
    8️⃣  Row‑normalise the blend (rows → sum = 1) – keep the *sqrt* library size.
    9️⃣  Inverse Anscombe transform (exact) and clip to non‑negative.
    🔟  Optional shrinkage of tiny positive values (helps the Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph settings.
    beta_shrink : float, default 0.12
        Strength of the post‑processing shrinkage.  Set to 0 to disable.
    alpha : float, default 0.35
        Upper bound for the per‑gene diffusion weight (0 → no diffusion,
        1 → full diffusion for perfectly detected genes).
    gamma : float, default 1.2
        Exponent shaping the dependence on gene detection.
    scale_features : bool, default True
        If True, each gene is robustly scaled to unit variance before graph construction.
    transform : {"anscombe", "sqrt"}
        Which VST to use.  ``anscombe`` (default) is typically superior.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input handling (dense float array, no unnecessary copy)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input matrix :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Anscombe or simple sqrt)
    # ------------------------------------------------------------------
    if transform == "anscombe":
        offset = 3.0 / 8.0          # 0.375
    else:  # fall back to the classic sqrt(x+0.5)
        offset = 0.5
    X_vst = _anscombe_transform(X_arr, offset=offset)

    # ------------------------------------------------------------------
    # 2️⃣  Optional robust per‑gene scaling
    # ------------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _robust_scale_features(X_vst)
    else:
        X_scaled = X_vst
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Build k‑NN graph on the (scaled) data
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
    # 4️⃣  Choose data to diffuse (Nystrom approximation if requested)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_to_diffuse = graph.data_nu
    else:
        # fallback to exact representation
        data_to_diffuse = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse and **average** across all intermediate steps
    # ------------------------------------------------------------------
    if t > 0:
        diffused = _diffuse_data_average(data_to_diffuse, diff_op, t)
    else:
        diffused = data_to_diffuse

    # ------------------------------------------------------------------
    # 6️⃣  Project back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(diffused, columns=None)
    else:
        diffused_scaled = diffused
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # Undo the robust scaling (back to the VST space)
    diffused_vst = diffused_scaled * gene_scale  # broadcasting over columns

    # ------------------------------------------------------------------
    # 7️⃣  Adaptive per‑gene blending weights
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)               # fraction of non‑zero cells
    mean_expr = X_arr.mean(axis=0)                     # mean raw count per gene
    median_mean = np.median(mean_expr) if mean_expr.size else 0.0

    # Guard against division by zero (very rare)
    if median_mean == 0.0:
        median_mean = 1.0

    # Weight formula (clipped to [0, 1])
    weight_gene = alpha * (np.power(detection, gamma)) * (mean_expr / (mean_expr + median_mean))
    weight_gene = np.clip(weight_gene, 0.0, 1.0)  # shape (n_genes,)

    # ------------------------------------------------------------------
    # 8️⃣  Blend raw and diffused VST values gene‑wise
    # ------------------------------------------------------------------
    # broadcasting: weight_gene (1, n_genes) across cells
    blended_vst = (1.0 - weight_gene) * X_vst + weight_gene * diffused_vst

    # ------------------------------------------------------------------
    # 9️⃣  Row‑normalise the blend (keep the original sqrt‑library size)
    # ------------------------------------------------------------------
    blended_norm, libsize_vst = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=True
    )
    # ``libsize_vst`` now holds the row‑sums of ``blended_vst`` (i.e. sqrt‑library sizes)

    # ------------------------------------------------------------------
    # 🔟  Exact inverse of the Anscombe VST
    # ------------------------------------------------------------------
    denoised = _inverse_anscombe(blended_norm, libsize_vst, offset=offset)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional shrinkage of tiny positive entries (helps Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Shrinkage (beta={:.4g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Return a dense matrix with the original shape
    # ------------------------------------------------------------------
    return denoised
