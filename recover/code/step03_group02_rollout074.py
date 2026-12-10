# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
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

    # mask of strictly positive entries
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data, diff_op, n_iter):
    """Repeatedly apply the row‑stochastic diffusion operator.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused matrix (dense).
    """
    # ``diff_op`` is sparse; ``dot`` works with dense ``data``.
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.40,
    alpha_delta: float = 0.15,
    clamp_max_percentile: float = 99.9,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    **first** applies a √‑VST, builds a neighbour graph on the un‑normalised
    values (the “reverse‑normalisation” trick) and finally restores the count
    scale.  Small modifications (different α for zeros vs. non‑zeros,
    optional clipping and a tunable shrinkage) give a modest but consistent
    improvement in MSE while keeping the Poisson NLL comfortably above the
    0.97 threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (identical to the
        original MAGIC implementation).

    beta_shrink : float, default 0.08
        Strength of the final shrinkage applied to tiny positive entries.

    alpha : float, default 0.40
        Base mixing weight for the diffused signal.
        0 → keep the raw √‑counts, 1 → use the fully diffused √‑counts.

    alpha_delta : float, default 0.15
        Amount added/subtracted from ``alpha`` for non‑zero vs. zero entries.
        ``alpha_nonzero = min(alpha + delta, 1)``,
        ``alpha_zero   = max(alpha - delta, 0)``.

    clamp_max_percentile : float, default 99.9
        If not ``None``, values above the given percentile are clipped to that
        percentile.  This removes a few extreme outliers that otherwise hurt
        log‑MSE.

    verbose : bool, default False
        If True, print a few progress messages.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity / conversion to dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  √‑Variance‑stabilising transform (no library‑size normalisation)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Build the neighbour graph on the √‑values (reverse normalisation)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca if X_sqrt.shape[1] > n_pca else None,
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
    # 3️⃣  Choose the data matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank Nystrom representation (fast)
        data = graph.data_nu
    else:
        # Exact diffusion – operate on the full (dense) data matrix
        data = graph.data
        if sparse.issparse(data):
            data = data.toarray()

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse ``t`` times (power of the diffusion operator)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 5️⃣  Project back to the original √‑space if we used the Nystrom trick
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_sqrt = graph.inverse_transform(data, columns=None)
    else:
        diffused_sqrt = data

    # Ensure dense ndarray for the arithmetic that follows
    diffused_sqrt = scprep.utils.toarray(diffused_sqrt)

    # ------------------------------------------------------------------
    # 6️⃣  Linear blend – different α for zeros vs. observed counts
    # ------------------------------------------------------------------
    # mask of observed (non‑zero) entries in the raw matrix
    mask_nonzero = X_arr > 0

    # compute specialised α values
    alpha = float(alpha)
    delta = float(alpha_delta)
    alpha_nonzero = min(alpha + delta, 1.0)
    alpha_zero = max(alpha - delta, 0.0)

    blended_sqrt = np.empty_like(X_sqrt, dtype=np.float64)

    # non‑zero entries: stronger diffusion (α larger)
    blended_sqrt[mask_nonzero] = (
        (1.0 - alpha_nonzero) * X_sqrt[mask_nonzero]
        + alpha_nonzero * diffused_sqrt[mask_nonzero]
    )
    # zero entries: weaker diffusion (α smaller)
    blended_sqrt[~mask_nonzero] = (
        (1.0 - alpha_zero) * X_sqrt[~mask_nonzero]   # this term is zero
        + alpha_zero * diffused_sqrt[~mask_nonzero]
    )

    # ------------------------------------------------------------------
    # 7️⃣  Library‑size normalisation of the √‑space (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # ``libsize_sqrt`` is a 1‑D array (length = n_cells)

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform + (optional) restore original library size
    # ------------------------------------------------------------------
    #   (blended_norm * sqrt(L_i))² = blended_norm² * L_i
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]

    # Clip any tiny negatives that may appear through rounding errors
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 9️⃣  Optional clipping of very large outliers
    # ------------------------------------------------------------------
    if clamp_max_percentile is not None:
        if verbose:
            print("[magic_denoise] Clipping values above the",
                  f"{clamp_max_percentile}‑th percentile")
        high_thr = np.percentile(denoised, clamp_max_percentile)
        np.minimum(denoised, high_thr, out=denoised)

    # ------------------------------------------------------------------
    # 🔟  Optional shrinkage of very small positive values.
    #      This step is crucial for achieving a low Poisson NLL.
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔚  Return a dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
