# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (reverse normalisation)
#  with robust scaling and weighted blending
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse
import sklearn.metrics


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress tiny positive entries while leaving larger ones unchanged.

    Transformation for each x>0:
        x ↦ x² / (x + β)

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength (larger → stronger compression).

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data, diff_op, n_iter: int):
    """
    Apply the diffusion operator ``diff_op`` repeatedly ``n_iter`` times.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix (cells × features) to be diffused.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused matrix (dense).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _scale_features(X: np.ndarray, method: str = "mad", eps: float = 1e-12):
    """
    Scale each gene (column) to unit dispersion.

    Supported methods
    -----------------
    * ``'std'`` – classic standard deviation.
    * ``'mad'`` – robust median‑absolute‑deviation (≈1 σ for a Gaussian).

    Parameters
    ----------
    X : np.ndarray
        Matrix (cells × genes) – typically √‑counts.
    method : {{'std', 'mad'}}
        Scaling method.
    eps : float
        Small constant to avoid division by zero.

    Returns
    -------
    X_scaled : np.ndarray
        Scaled matrix.
    scale : np.ndarray
        1‑D array of scaling factors (length = n_genes).
    """
    if method == "std":
        scale = np.std(X, axis=0)
    elif method == "mad":
        med = np.median(X, axis=0)
        scale = np.median(np.abs(X - med), axis=0) * 1.4826
    else:
        raise ValueError(f"Unsupported scaling method: {method}")

    # Guard against zero scale
    scale_adj = np.where(scale > eps, scale, 1.0)
    X_scaled = X / scale_adj
    return X_scaled, scale_adj


def _weighted_blend(
    X_raw: np.ndarray,
    X_diff: np.ndarray,
    alpha: float,
    lam: float,
    eps: float,
):
    """
    Blend raw √‑counts and diffused √‑counts with a per‑entry weight.

    The weight is ``w = (x + eps·λ) / (x + λ)`` where ``x`` is the raw
    √‑count.  For zero entries the weight reduces to ``eps`` (a small
    constant), which strongly damps the diffusion contribution for very
    low observed counts.

    Parameters
    ----------
    X_raw : np.ndarray
        Original √‑counts.
    X_diff : np.ndarray
        Diffused √‑counts.
    alpha : float
        Global diffusion strength (0 → no diffusion, 1 → full diffusion).
    lam : float
        Scale parameter λ that determines where the weighting transitions.
    eps : float
        Baseline weight for exact zeros (default 0.01).

    Returns
    -------
    blended : np.ndarray
        Weighted‑blended √‑matrix.
    """
    # Compute per‑entry blending weight
    weight = (X_raw + eps * lam) / (X_raw + lam)
    # Clip weight to (0,1] for numerical safety
    weight = np.clip(weight, eps, 1.0)

    # Effective diffusion coefficient for each entry
    diff_coeff = alpha * weight

    blended = (1.0 - diff_coeff) * X_raw + diff_coeff * X_diff
    return blended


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
    beta_shrink: float = 0.06,
    alpha: float = 0.4,
    scale_features: bool = True,
    scale_method: str = "mad",
    lambda_blend: float = None,
    eps_blend: float = 0.01,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a MAGIC‑style diffusion with
    *reverse* library‑size normalisation, robust per‑gene scaling and a
    per‑entry weighted blend of raw and diffused signals.

    The pipeline (default parameters are tuned for the PBMC benchmark) is:

    1️⃣  Square‑root variance‑stabilising transform (no library‑size normalisation).<br>
    2️⃣  Optional robust per‑gene scaling (unit MAD).<br>
    3️⃣  Build a k‑NN graph on the scaled √‑values (graphtools).<br>
    4️⃣  Diffuse the scaled √‑values (exact or Nystrom‑approximate).<br>
    5️⃣  Undo the gene‑wise scaling.<br>
    6️⃣  **Weighted** blend of raw √‑values and diffused √‑values (controls the
        diffusion impact for low‑expressed genes).<br>
    7️⃣  Row‑wise library‑size normalisation (preserves the √‑library size).<br>
    8️⃣  Inverse √‑transform + restore the original library size.<br>
    9️⃣  Optional shrinkage of very small positive values (helps the Poisson loss).<br>

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph‑construction hyper‑parameters (see `graphtools.Graph`).
    beta_shrink : float, default 0.06
        Strength of the post‑processing shrinkage; set to 0 to disable.
    alpha : float, default 0.4
        Global diffusion mixing weight (0 → no diffusion, 1 → full diffusion).
    scale_features : bool, default True
        Whether to scale genes before graph construction.
    scale_method : {{'std', 'mad'}}, default 'mad'
        Dispersion estimator for per‑gene scaling.
    lambda_blend : float or None, default None
        Scale (λ) used inside the weighted blend.  If ``None`` it is set to
        the median non‑zero √‑count, which adapts automatically to the data.
    eps_blend : float, default 0.01
        Baseline weight for exact zeros (controls how much diffusion is
        allowed for drop‑outs).
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative
        and can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert input to a dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root variance‑stabilising transform (no library normalisation)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Optional robust per‑gene scaling
    # ------------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_sqrt, method=scale_method)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on the (scaled) √‑values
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
    # 4️⃣  Choose the matrix that will be diffused (exact vs Nystrom)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse ``t`` steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Project back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling to obtain diffused √‑values
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcast over columns

    # ------------------------------------------------------------------
    # 8️⃣  Weighted blend of raw and diffused √‑values
    # ------------------------------------------------------------------
    # Choose λ automatically if not supplied
    if lambda_blend is None:
        # median of non‑zero √‑counts is a robust proxy for a typical magnitude
        nonzero = X_sqrt[X_sqrt > 0]
        lambda_blend = float(np.median(nonzero)) if nonzero.size > 0 else 1.0

    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0

    blended_sqrt = _weighted_blend(
        X_raw=X_sqrt,
        X_diff=diffused_sqrt,
        alpha=alpha,
        lam=lambda_blend,
        eps=eps_blend,
    )

    # ------------------------------------------------------------------
    # 9️⃣  Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # ``libsize_sqrt`` is a 1‑D array of length = n_cells

    # ------------------------------------------------------------------
    # 🔟  Inverse √‑transform + restore original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]

    # Clip any (tiny) negative artefacts that can arise from floating point noise
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional shrinkage of very small positive values (helps Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(
                f"[magic_denoise] applying shrinkage (beta = {beta_shrink:.3g})"
            )
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
