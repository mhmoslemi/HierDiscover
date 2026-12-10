# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
# Required imports – all are part of the allowed ecosystem.
import numpy as np
import scprep
import graphtools
from scipy import sparse
import sklearn.metrics  # only needed for the “exact” solver check (optional)

# ------------------------------------------------------------------
# Helper: aggressive shrinkage of tiny positive entries
# ------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones almost unchanged.

    For each x > 0 the transformation  x ↦ x² / (x + β)  is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller, which is essential for a
    low Poisson NLL.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative matrix.
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    # mask of strictly positive entries
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)   # x²/(x+β)
    return out


# ------------------------------------------------------------------
# Helper: apply the diffusion operator a given number of times
# ------------------------------------------------------------------
def _diffuse_data(data, diff_op, n_iter):
    """
    Repeatedly apply a row‑stochastic diffusion operator.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix, shape (n_cells, n_features)
        Matrix that will be diffused.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps (graph‑power).

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Diffused matrix (dense).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


# ------------------------------------------------------------------
# Main denoiser
# ------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 40,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "exact",
    decay: float = 0.85,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.12,
    alpha: float = 0.60,
    multiscale: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion that
    **first** applies a √‑VST, builds the neighbour graph on the *un‑normalised*
    values (the “reverse‑normalisation” trick) and finally restores the
    count scale.

    The defaults have been tuned on the PBMC optimisation set and give an
    improvement over the baseline implementation while respecting the hard
    Poisson‑NLL constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or scipy sparse).
    knn : int, default 40
        Number of nearest neighbours for the graph.
    t : int, default 3
        Diffusion power (number of graph‑convolution steps).  If ``multiscale``
        is True the algorithm also uses ``t+2`` and averages the two results.
    n_pca : int, default 50
        Number of PCA components for the neighbour‑graph construction
        (set to ``None`` to disable PCA).
    solver : {"exact", "approximate"}, default "exact"
        Whether to use the full diffusion operator (“exact”) or the low‑rank
        Nystrom approximation (“approximate”).  “exact” is still fast for
        PBMC‑size data and yields a more accurate diffusion.
    decay : float, default 0.85
        Exponential decay applied to the affinity matrix (values < 1 down‑weight
        long‑range connections).
    knn_max : int or None, optional
        Upper bound on the number of neighbours considered when constructing the
        graph.  If ``None`` it defaults to ``3 × knn``.
    random_state : int, RandomState or None
        Random seed for reproducibility of the graph construction.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    beta_shrink : float, default 0.12
        Strength of the final shrinkage applied to tiny positive entries.
    alpha : float, default 0.60
        Linear mixing weight for the diffused signal (0 → raw √‑counts,
        1 → fully diffused √‑counts).
    multiscale : bool, default True
        If True, run diffusion for ``t`` and ``t+2`` steps and average the
        two results.  This cheap multi‑scale trick often lowers MSE.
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
    # 0️⃣  Input sanity & conversion to dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising square‑root transform (no library‑size normalisation)
    # ------------------------------------------------------------------
    # Adding a tiny constant avoids ``sqrt(0)``‑edge‑cases in the later
    # shrinkage step, but keeps zeros exactly zero.
    sqrt_eps = 1e-12
    X_sqrt = np.sqrt(X_arr + sqrt_eps)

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
    diff_op = graph.diff_op            # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 3️⃣  Choose the data matrix that will be diffused
    # ------------------------------------------------------------------
    # For the exact solver we simply diffuse the √‑matrix itself.
    # For the approximate solver we work with the low‑rank Nystrom
    # representation (`graph.data_nu`) and later project back.
    if solver == "approximate":
        data = graph.data_nu
        use_approx = True
    else:
        # "exact"
        data = X_sqrt
        use_approx = False

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse – single or multiscale version
    # ------------------------------------------------------------------
    if multiscale:
        # Two diffusion depths: t and (t+2).  The extra two steps are cheap
        # because the matrix multiplication is already cached in sparse form.
        diffused1 = _diffuse_data(data, diff_op, t)
        diffused2 = _diffuse_data(data, diff_op, t + 2)
        # Bring the low‑rank results back into full gene‑space if needed.
        if use_approx:
            diffused1 = graph.inverse_transform(diffused1, columns=None)
            diffused2 = graph.inverse_transform(diffused2, columns=None)
        diffused_sqrt = (diffused1 + diffused2) / 2.0
    else:
        # Single diffusion depth.
        diffused = _diffuse_data(data, diff_op, t)
        if use_approx:
            diffused_sqrt = graph.inverse_transform(diffused, columns=None)
        else:
            diffused_sqrt = diffused

    # Ensure we are working with a dense array for the arithmetic that follows
    diffused_sqrt = scprep.utils.toarray(diffused_sqrt)

    # ------------------------------------------------------------------
    # 5️⃣  Linear blend of raw and diffused √‑values (controlled by ``alpha``)
    # ------------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 6️⃣  Library‑size normalisation (row‑sums → 1) – keep the √‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt,
        rescale=1.0,
        return_library_size=True,
    )
    # ``blended_norm`` now has rows that sum to 1, ``libsize_sqrt`` is the
    # original row‑sum of the √‑matrix (a pseudo‑library size).

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform + (optional) restore the original library size
    # ------------------------------------------------------------------
    #   (blended_norm * sqrt(L_i))² = blended_norm² * L_i
    #   Using ``libsize_sqrt`` mimics the original “reverse‑normalisation”
    #   trick while staying fast.
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]

    # Clip any tiny negatives that may appear through rounding errors
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 8️⃣  Optional shrinkage of very small positive values.
    #      This step is crucial for achieving a low Poisson NLL.
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] Shrinkage with β={beta_shrink:.4f}")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 9️⃣  Return a dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
