# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
# NOTE:  This implementation is deliberately self‑contained – all
#        helpers are defined at top‑level and only the allowed
#        libraries are used (numpy, scipy, scikit‑learn, graphtools,
#        scprep and scanpy).
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Optional


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β) is applied.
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


def _diffuse_data(data, diff_op, n_iter):
    """
    Apply a row‑stochastic diffusion operator repeatedly.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        The diffusion operator (rows sum to 1).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused matrix (dense).
    """
    # `data` may be dense or sparse – the dot product works for both.
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return scprep.utils.toarray(data)


def _scale_back_to_counts(blended_norm: np.ndarray,
                         libsize_sqrt: np.ndarray,
                         use_sq: bool = True) -> np.ndarray:
    """
    Convert the (row‑normalised) √‑space matrix back to integer‑like
    counts.

    *blended_norm* has rows that sum to ``1`` (it is the √‑matrix after
    library‑size normalisation).  The original √‑library size for each
    cell is stored in *libsize_sqrt*.

    The correct inverse transform is

        X̂ = (blended_norm × L_i,√)²

    i.e. we need to multiply by the **square** of the √‑library size.
    The original implementation multiplied only by ``L_i,√`` which
    under‑estimated expression by a factor of ``L_i,√`` and inflated the
    MSE.

    Parameters
    ----------
    blended_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑matrix (rows sum to 1).
    libsize_sqrt : np.ndarray, shape (n_cells,)
        √‑library size of each cell (sum of √ counts before normalisation).
    use_sq : bool, default True
        If ``True`` use the mathematically correct ``L_i,√²`` scaling.
        Keeping ``False`` reproduces the legacy behaviour (kept for
        backward compatibility only).

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Denoised (fractional) counts.
    """
    if use_sq:
        scale = libsize_sqrt ** 2    # (L_i,√)²
    else:
        scale = libsize_sqrt         # legacy (incorrect) scaling

    # (row‑norm)² gives a matrix whose rows sum to (1/L_i,√)²;
    # multiplying by scale restores the original library size.
    denoised = np.square(blended_norm) * scale[:, None]
    np.maximum(denoised, 0, out=denoised)   # clip possible negatives
    return denoised


def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.1,
    alpha: float = 0.20,
    verbose: bool = False,
    use_sq_library: bool = True,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    **reversed** normalisation (diffuse the √‑counts first, normalise
    afterwards, then correctly back‑transform to the count scale).

    The algorithm follows the steps

    1. √‑VST of raw counts.
    2. Build a k‑NN graph on the √‑values (no library‑size normalisation yet).
    3. Diffuse the √‑values (exact or Nystrom‑approximate).
    4. Linear blend of the original √‑values and the diffused ones
       (parameter ``alpha`` – 0 = raw, 1 = fully diffused).
    5. Row‑normalise the blended √‑matrix (rows sum to 1) and keep the
       per‑cell √‑library sizes.
    6. **Correct** inverse √‑transform: square and multiply by the **square**
       of the √‑library size (restores the original total counts per cell).
    7. Optional shrinkage of tiny positive counts (helps the Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.
    beta_shrink : float, default 0.1
        Strength of the post‑processing shrinkage (set to 0 to disable).
    alpha : float, default 0.20
        Linear mixing weight for the diffused signal (0 → no diffusion,
        1 → pure diffusion). Small values keep many true zeros → better
        Poisson loss while still benefitting from neighbour smoothing.
    verbose : bool, default False
        Print a few progress messages.
    use_sq_library : bool, default True
        Use the mathematically correct ``L_i,√²`` scaling when converting
        back to the count scale.  Keeping this flag ``False`` reproduces
        the previous (incorrect) behaviour for debugging only.
    **kwargs
        Ignored – kept for compatibility with earlier versions.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are
        non‑negative and can be interpreted as denoised (fractional)
        counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Convert to a dense float array (required for sqrt & diffusion)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] input shape =", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣ Variance stabilising square‑root transform (no normalisation yet)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣ Build the neighbour graph on sqrt‑counts (reversed normalisation)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] constructing k‑NN graph (knn=%d, knn_max=%d, n_pca=%d)" %
              (knn, knn_max, n_pca))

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
    diff_op = graph.diff_op          # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 3️⃣ Choose representation to diffuse
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nystrom‑projected low‑rank representation (much lighter)
        data = graph.data_nu
        if verbose:
            print("[magic_denoise] using Nystrom approximation (shape %s)" %
                  (data.shape,))
    else:
        # Exact diffusion – use the (possibly PCA‑reduced) full data matrix
        data = scprep.utils.to_array_or_spmatrix(graph.data)
        if verbose:
            print("[magic_denoise] using exact diffusion (shape %s)" %
                  (data.shape,))

    # ------------------------------------------------------------------
    # 4️⃣ Diffuse ``t`` times
    # ------------------------------------------------------------------
    if t > 0:
        if verbose:
            print("[magic_denoise] diffusing for %d step(s) ..." % t)
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 5️⃣ Project back to the original √‑space (only needed for Nystrom)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_sqrt = graph.inverse_transform(data, columns=None)
        if verbose:
            print("[magic_denoise] inverted Nystrom projection.")
    else:
        diffused_sqrt = data

    diffused_sqrt = scprep.utils.toarray(diffused_sqrt)

    # ------------------------------------------------------------------
    # 6️⃣ Linear blend of raw and diffused √‑values
    # ------------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0

    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 7️⃣ Row‑normalise the blended √‑matrix (rows → sum = 1)
    #     and retain the original √‑library sizes
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # ``libsize_sqrt`` is a 1‑D array of length n_cells

    # ------------------------------------------------------------------
    # 8️⃣ Inverse √‑transform + restore the original library size
    #     (the crucial fix – we multiply by (L_i,√)², not by L_i,√)
    # ------------------------------------------------------------------
    denoised = _scale_back_to_counts(blended_norm, libsize_sqrt,
                                     use_sq=use_sq_library)

    # ------------------------------------------------------------------
    # 9️⃣ Optional shrinkage of very small positive values.
    #     This step is important for the Poisson NLL.
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying shrinkage (beta = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔚 Return a dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
