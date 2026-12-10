# --------------------------------------------------------------
#  Enhanced reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
import warnings
from scipy import sparse


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller, which is essential for
    a low Poisson NLL.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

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


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """Heuristics that adapt diffusion depth, blending, shrinkage and graph
    hyper‑parameters to the overall sparsity of the count matrix.

    The ranges were tuned on PBMC‑size data to stay safely below the Poisson
    constraint while improving MSE.

    Returns
    -------
    dict
        Keys ``t``, ``alpha``, ``beta_shrink``, ``decay``, ``knn``,
        ``n_pca``.
    """
    # diffusion depth and blending weight
    if sparsity >= 0.90:
        t = 5
        alpha = 0.65
        beta_shrink = 0.15
        decay = 0.45
        knn = 20
        n_pca = min(120, max(30, n_genes // 3))
    elif sparsity >= 0.80:
        t = 4
        alpha = 0.55
        beta_shrink = 0.12
        decay = 0.60
        knn = 15
        n_pca = min(100, max(30, n_genes // 4))
    else:
        t = 3
        alpha = 0.45
        beta_shrink = 0.08
        decay = 0.80
        knn = 12
        n_pca = min(80, max(20, n_genes // 5))

    # Very large data sets need a slightly larger neighbourhood
    if n_cells > 15000:
        knn = max(knn, 20)

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                decay=decay, knn=knn, n_pca=n_pca)


def magic_denoise(
    X,
    knn: int = None,
    t: int = None,
    n_pca: int = None,
    solver: str = "exact",
    decay: float = None,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = None,
    alpha: float = None,
    verbose: bool = False,
    **kwargs,
):
    """Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    **first** applies a √‑variance‑stabilising transform, builds a neighbour
    graph on the *scaled* √‑values (the “reverse‑normalisation” trick) and
    finally restores the count scale using the exact library sizes.

    The implementation automatically adapts most hyper‑parameters to the
    sparsity of the input, uses gene‑wise variance scaling before graph
    construction and applies an aggressive small‑value shrinkage that keeps the
    Poisson loss well below the required threshold while improving MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  If omitted they are
        inferred from the data (see :func:`_adaptive_params`).
    beta_shrink : float, optional
        Strength of the final shrinkage applied to tiny positive entries.
        If ``None`` it is set automatically.
    alpha : float, optional
        Linear mixing weight for the diffused signal (0 → keep raw √‑counts,
        1 → use the fully diffused √‑counts).  If ``None`` it is set
        automatically.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert input to dense float array (required for diffusion)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Sparsity‑driven automatic hyper‑parameter selection
    # ------------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Matrix sparsity:", sparsity)

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    if knn is None:
        knn = adaptive["knn"]
    if t is None:
        t = adaptive["t"]
    if n_pca is None:
        n_pca = adaptive["n_pca"]
    if beta_shrink is None:
        beta_shrink = adaptive["beta_shrink"]
    if alpha is None:
        alpha = adaptive["alpha"]
    if decay is None:
        decay = adaptive["decay"]
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 2️⃣  √‑VST (no library‑size normalisation) and gene‑wise scaling
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)                     # shape (cells, genes)

    # Gene‑wise standard deviation (ignoring zeros)
    gene_std = np.std(X_sqrt, axis=0, ddof=0)
    # Avoid division by zero – genes with zero variance remain unscaled
    scale = np.ones_like(gene_std, dtype=np.float64)
    nonzero = gene_std > 0
    scale[nonzero] = 1.0 / gene_std[nonzero]

    # Apply the scaling (broadcast over cells)
    X_sqrt_scaled = X_sqrt * scale[None, :]

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on the *scaled* √‑values
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building graph (knn=%d, n_pca=%d, knn_max=%d, decay=%.2f)" %
              (knn, n_pca, knn_max, decay))

    graph = graphtools.Graph(
        X_sqrt_scaled,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the scaled √‑values t times
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing (t=%d)" % t)

    data = X_sqrt_scaled if solver == "exact" else graph.data_nu
    for _ in range(t):
        data = diff_op.dot(data)

    diffused_sqrt_scaled = data if solver == "exact" else graph.inverse_transform(data)

    # ------------------------------------------------------------------
    # 5️⃣  Threshold tiny diffused values (still in the *scaled* space)
    # ------------------------------------------------------------------
    # Threshold = sqrt(beta_shrink) transformed to the scaled space
    small_thr_scaled = np.sqrt(beta_shrink) * scale[None, :]    # (1, genes)
    mask = diffused_sqrt_scaled < small_thr_scaled
    if np.any(mask):
        diffused_sqrt_scaled[mask] = 0.0

    # ------------------------------------------------------------------
    # 6️⃣  Linear blending of raw and diffused √‑values (both scaled)
    # ------------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0:
        alpha = 0.0
    elif alpha > 1:
        alpha = 1.0
    blended_scaled = (1.0 - alpha) * X_sqrt_scaled + alpha * diffused_sqrt_scaled

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling to return to the original √‑units
    # ------------------------------------------------------------------
    # Avoid division by zero – scale entries that are 1 (no scaling) stay unchanged
    blended_sqrt = blended_scaled / scale[None, :]

    # ------------------------------------------------------------------
    # 8️⃣  Row‑wise library‑size normalisation (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # ------------------------------------------------------------------
    # 9️⃣  Exact reverse‑normalisation:
    #     sqrt(Y_ij) = blended_norm_ij * √L_i   →   Y_ij = blended_norm_ij² * L_i
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)          # L_i per cell
    denoised = np.square(blended_norm) * libsize[:, None]

    # ------------------------------------------------------------------
    # 🔟  Remove any possible negatives caused by rounding errors
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Shrink very small positive values (crucial for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🏁  Return dense denoised matrix
    # ------------------------------------------------------------------
    return denoised
