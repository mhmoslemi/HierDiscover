# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries.

    For every x > 0 the mapping  x ↦ x²/(x+β)  is applied (zero stays zero).
    This heavily penalises tiny predictions – essential for a low Poisson NLL.

    Parameters
    ----------
    X : np.ndarray, non‑negative, shape (cells, genes)
    beta : float
        Shrinkage strength – larger β yields stronger compression.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _row_normalize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row‑wise L1 normalisation (rows sum to 1).

    Returns the normalised matrix and the original row sums.
    """
    row_sum = X.sum(axis=1)
    # protect against division by zero
    scale = np.reciprocal(row_sum, where=row_sum != 0, out=np.zeros_like(row_sum))
    X_norm = X * scale[:, None]
    return X_norm, row_sum


def _diffuse(data, diff_op, n_iter: int):
    """Apply a row‑stochastic diffusion operator `n_iter` times."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 2,
    n_pca: int | None = None,
    solver: str = "exact",            # "exact" (default) or "approximate"
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.04,
    alpha: float = 0.5,
    zero_cutoff: float = 0.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion.

    The routine follows the “reverse‑normalisation” recipe that works best
    for the Poisson negative‑log‑likelihood, while the added tweaks tend to
    lower the mean‑squared error on the log‑normalised test data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools``).

    beta_shrink : float, default 0.04
        Strength of the final shrinkage applied to tiny positive entries
        (larger → stronger compression).

    alpha : float in [0, 1], default 0.5
        Linear mixing weight between the raw √‑counts and the diffused
        √‑counts.  ``0`` → keep the raw √‑counts, ``1`` → use the fully
        diffused √‑counts.

    zero_cutoff : float, default 0.0
        After shrinkage, any entry < ``zero_cutoff`` is set to exact zero.
        Use a small positive value (e.g. 0.01) if you want additional
        strict sparsity.

    verbose : bool, default False
        If ``True``, progress messages are printed.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative
        and can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Convert to dense float array (scprep handles sparse inputs)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising √‑transform (no library‑size normalisation)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Choose a sensible default for PCA dimensionality
    # ------------------------------------------------------------------
    if n_pca is None:
        n_pca = min(100, n_genes, max(10, n_cells // 5))

    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 3️⃣  Build the neighbour graph on the √‑values (reverse normalisation)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building k‑NN graph (knn=%d, n_pca=%d) …" % (knn, n_pca))

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca,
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
    # 4️⃣  Choose the matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank Nyström representation (fast, but a slight approximation)
        data = graph.data_nu
    else:
        # Exact diffusion – operate on the (optionally PCA‑reduced) data
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Apply diffusion (t steps)
    # ------------------------------------------------------------------
    if t > 0:
        if verbose:
            print("[magic_denoise] Diffusing for t=%d steps …" % t)
        data = _diffuse(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Project back to the original √‑gene space if we used Nyström
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_sqrt = graph.inverse_transform(data, columns=None)
    else:
        diffused_sqrt = data

    diffused_sqrt = scprep.utils.toarray(diffused_sqrt)

    # ------------------------------------------------------------------
    # 7️⃣  Linear blend of raw and diffused √‑values (controlled by ``alpha``)
    # ------------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 8️⃣  Library‑size normalisation in √‑space (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )   # libsize_sqrt == row‑sum of ``blended_sqrt``

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform **and** restore the *original* library size
    # ------------------------------------------------------------------
    #   (blended_norm * √L_i)² = blended_norm² * L_i
    #   Using the *actual* total counts per cell (L_i) instead of the
    #   √‑library‑size sum removes a systematic bias in the absolute scale.
    original_libsize = X_arr.sum(axis=1)                     # L_i
    denoised = np.square(blended_norm) * original_libsize[:, None]

    # ------------------------------------------------------------------
    # 🔟  Optional shrinkage of tiny positive values (crucial for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (beta={})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Zero‑cutoff (helps the Poisson term even more)
    # ------------------------------------------------------------------
    if zero_cutoff > 0.0:
        denoised[denoised < zero_cutoff] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Guard against negative rounding artefacts
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        print("[magic_denoise] Finished – returning matrix of shape", denoised.shape)

    return denoised
