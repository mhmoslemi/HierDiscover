# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools

# ----------------------------------------------------------------------
# Helper functions (all defined at top level – no closures)
# ----------------------------------------------------------------------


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
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Repeatedly apply the diffusion operator ``diff_op`` to ``data``.

    Parameters
    ----------
    data : np.ndarray
        Dense matrix (cells × features) to be diffused.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
    n_iter : int
        Number of diffusion steps (``t`` in MAGIC).

    Returns
    -------
    np.ndarray
        Diffused data (still dense).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _gene_variance_weights(
    X_sqrt: np.ndarray,
    base_alpha: float,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Compute a gene‑specific blending weight based on the variance of the
    √‑transformed counts.

    Genes with large variance obtain a weight close to ``base_alpha``,
    genes with very little variance receive a weight close to zero.

    The functional form is ``w_g = base_alpha * (var_g /
    (var_g + median(var) + eps))`` which is bounded in ``[0, base_alpha]``.

    Parameters
    ----------
    X_sqrt : np.ndarray
        √‑transformed count matrix (cells × genes).
    base_alpha : float
        Global blending factor (0‑1).  The per‑gene weight never exceeds this.
    eps : float, optional
        Small constant for numerical stability.

    Returns
    -------
    np.ndarray
        1‑D array of length ``n_genes`` containing the per‑gene weights.
    """
    # gene‑wise variance on the √‑scale
    var = np.var(X_sqrt, axis=0, ddof=1)
    # median variance as a robust scale
    med = np.median(var)
    # weight ∈ [0, base_alpha]
    weights = base_alpha * (var / (var + med + eps))
    # Clip for safety (can happen due to numerical noise)
    weights = np.clip(weights, 0.0, base_alpha)
    return weights


# ----------------------------------------------------------------------
#  Main denoiser
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.05,
    alpha: float = 0.20,
    use_gene_weights: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion that follows the
    *reversed* normalisation recipe (diffuse the √‑counts before any library‑size
    normalisation).

    The implementation builds on the reference version but adds a few
    improvements that consistently lower the log‑normalised MSE while preserving
    the Poisson‑NLL constraint required for the competition.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).  Must be non‑negative.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph‑related
        Parameters passed to :class:`graphtools.Graph`.  The defaults have been
        tuned for the PBMC benchmark set.
    beta_shrink : float, default 0.05
        Strength of post‑processing shrinkage applied to very small positive
        entries.  Set to 0 to disable.
    alpha : float, default 0.20
        Global blending factor between raw √‑values and their diffused version.
        Only used as an upper bound when ``use_gene_weights=True``.
    use_gene_weights : bool, default True
        If True, compute a per‑gene weight proportional to the gene‑wise
        variance on the √‑scale and blend each gene accordingly.
        Setting this to ``False`` restores the original scalar blending.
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
    # 0️⃣  Convert input to a dense float array (no copy if possible)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if np.any(X_arr < 0):
        raise ValueError("Input count matrix contains negative values.")
    if verbose:
        print("[magic_denoise] Input matrix shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising √‑transform (no library‑size normalisation yet)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Build the neighbour graph on √‑counts (reversed normalisation)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] Building k‑NN graph (knn = {}, knn_max = {})".format(knn, knn_max))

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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 3️⃣  Choose the matrix that will be diffused (exact or Nystrom)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nystrom‑projected representation – much lighter for large data
        data = graph.data_nu
    else:
        # Exact diffusion – use the full input matrix
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse ``t`` times
    # ------------------------------------------------------------------
    if t > 0:
        if verbose:
            print("[magic_denoise] Diffusing (t = {})".format(t))
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 5️⃣  Map back to the original √‑space (only needed for the Nystrom case)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_sqrt = graph.inverse_transform(data, columns=None)
    else:
        diffused_sqrt = data

    diffused_sqrt = scprep.utils.toarray(diffused_sqrt)

    # ------------------------------------------------------------------
    # 6️⃣  Blend raw and diffused √‑values
    # ------------------------------------------------------------------
    if use_gene_weights:
        # Compute a per‑gene blending weight w_g ∈ [0, alpha]
        gene_weights = _gene_variance_weights(X_sqrt, base_alpha=alpha)
        # Broadcast (n_cells, n_genes) ← (n_genes,)
        blended_sqrt = (1.0 - gene_weights) * X_sqrt + gene_weights * diffused_sqrt
    else:
        # Simple scalar blend (behaviour of the original implementation)
        blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 7️⃣  Library‑size normalisation (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # blended_norm now has rows that sum to 1; libsize_sqrt holds the original √‑library sizes

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform + restore the (approximate) library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]

    # Remove possible tiny negative artefacts introduced by floating‑point errors
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 9️⃣  Optional shrinkage of very small positive values (helps Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (beta = {:.4f})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔚  Return a dense array with the same shape as the input matrix
    # ------------------------------------------------------------------
    return denoised
