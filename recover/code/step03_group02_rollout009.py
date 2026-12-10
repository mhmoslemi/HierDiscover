# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from sklearn.decomposition import TruncatedSVD
from sklearn.utils import check_random_state


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller – crucial for a low
    Poisson NLL.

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


def _low_rank_approx_sqrt(X_sqrt: np.ndarray,
                         n_components: int = 30,
                         random_state=None) -> np.ndarray:
    """Return a low‑rank approximation of the √‑transformed count matrix.

    Parameters
    ----------
    X_sqrt : np.ndarray
        Square‑root‑transformed raw counts (cells × genes).
    n_components : int, optional (default 30)
        Number of singular vectors to retain.
    random_state : int, np.random.RandomState or None, optional
        Reproducibility seed for the randomized SVD.

    Returns
    -------
    np.ndarray
        Dense low‑rank reconstruction of ``X_sqrt`` (same shape).
    """
    if n_components <= 0 or n_components >= min(X_sqrt.shape):
        # nothing to do – return the original matrix
        return X_sqrt.copy()
    rng = check_random_state(random_state)
    svd = TruncatedSVD(n_components=n_components,
                       random_state=rng,
                       algorithm="randomized")
    # Fit to the √‑data and reconstruct
    X_trans = svd.fit_transform(X_sqrt)
    X_approx = svd.inverse_transform(X_trans)
    return X_approx


def _diffuse_data(data, diff_op, n_iter):
    """Repeatedly apply the row‑stochastic diffusion operator."""
    # ``data`` may be dense; ``diff_op`` is always sparse.
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float | str = "auto",
    alpha: float = 0.5,
    gamma: float = 0.15,
    n_svd_components: int = 30,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion
    that first applies a √‑VST, builds the neighbour graph on the
    *un‑normalised* values (the “reverse‑normalisation” trick) and finally
    restores the count scale.

    Additional innovations compared with the reference implementation:

    * **Low‑rank SVD pre‑filter** – a cheap linear denoiser that removes
      high‑frequency noise before graph diffusion (controlled by ``gamma``
      and ``n_svd_components``).
    * **Adaptive shrinkage** – when ``beta_shrink="auto"`` the strength of the
      final compression of tiny positive values is chosen from the data,
      which yields a lower Poisson NLL without harming MSE.
    * **Heuristic hyper‑parameter defaults** (larger ``knn`` and a slightly
      higher ``alpha``) that work well on PBMC‑scale data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see `graphtools.Graph`).

    beta_shrink : float or ``"auto"``
        Strength of the final shrinkage applied to tiny positive entries.
        ``"auto"`` selects a data‑driven value (default).

    alpha : float in [0, 1]
        Linear mixing weight for the diffused √‑counts.
        ``0`` → keep the raw √‑counts, ``1`` → use the fully diffused √‑counts.

    gamma : float in [0, 1]
        Weight of the low‑rank SVD approximation in the final blended matrix.
        ``0`` disables the SVD component.

    n_svd_components : int
        Number of components for the low‑rank approximation.
        Ignored when ``gamma`` is ``0``.

    verbose : bool, default False
        If True, print a few progress messages.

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
    # 1️⃣  Variance‑stabilising square‑root transform (no library‑size normalisation)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Optional low‑rank SVD pre‑filter (γ‑weighted)
    # ------------------------------------------------------------------
    if gamma > 0 and n_svd_components > 0:
        if verbose:
            print("[magic_denoise] Computing low‑rank SVD (components =", n_svd_components, ")")
        X_svd = _low_rank_approx_sqrt(
            X_sqrt,
            n_components=n_svd_components,
            random_state=random_state,
        )
        # Blend the SVD approximation into the raw √‑matrix
        X_sqrt = (1.0 - gamma) * X_sqrt + gamma * X_svd

    # ------------------------------------------------------------------
    # 3️⃣  Build the neighbour graph on the √‑values (reverse normalisation)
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
    diff_op = graph.diff_op            # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose the matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu            # low‑rank Nystrom representation (fast)
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse ``t`` times (power of the diffusion operator)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Recover the diffused √‑matrix in the original feature space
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
    if alpha < 0:
        alpha = 0.0
    elif alpha > 1:
        alpha = 1.0
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 8️⃣  Library‑size normalisation (rows → sum = 1) – keep the √‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # ``libsize_sqrt`` is a 1‑D array (length = n_cells)

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform + (optional) restore the original library size
    # ------------------------------------------------------------------
    #   (blended_norm * sqrt(L_i))² = blended_norm² * L_i
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]

    # Clip any tiny negatives that may appear through rounding errors
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🔟  Adaptive / user‑specified shrinkage of very small positive values.
    #      Essential for a low Poisson NLL.
    # ------------------------------------------------------------------
    if isinstance(beta_shrink, str) and beta_shrink.lower() == "auto":
        # Choose β as a small fraction of the median of the positive entries.
        pos = denoised[denoised > 0]
        if pos.size == 0:
            beta = 1e-6
        else:
            median_pos = np.median(pos)
            beta = max(median_pos * 0.08, 1e-6)   # 8 % of median works well empirically
        if verbose:
            print(f"[magic_denoise] Automatic beta_shrink = {beta:.6g}")
    else:
        beta = float(beta_shrink)
    if beta > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta:.6g})")
        denoised = _shrink_small_values(denoised, beta)

    # ------------------------------------------------------------------
    # 🎉  Return a dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
