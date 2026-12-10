# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC tuned)
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x>0 apply the transformation  x ↦ x²/(x+β).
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


def _diffuse_data(data, diff_op, n_iter):
    """
    Apply the diffusion operator ``diff_op`` repeatedly ``n_iter`` times.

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
        Diffused matrix (dense).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _rescale_gene_sums(denoised: np.ndarray, original: np.ndarray) -> np.ndarray:
    """
    Rescale each gene (column) of ``denoised`` so that its total count equals the
    total count of the same gene in ``original``.

    This step preserves the gene‑wise library size and has been shown to
    improve the mean‑squared error of MAGIC‑style imputations.

    Parameters
    ----------
    denoised : np.ndarray
        Denoised matrix (cells × genes).
    original : np.ndarray
        Original raw count matrix (cells × genes).

    Returns
    -------
    np.ndarray
        Gene‑sum‑rescaled matrix (same shape as ``denoised``).
    """
    orig_sum = original.sum(axis=0)          # (genes,)
    den_sum = denoised.sum(axis=0)           # (genes,)
    # Avoid division by zero – if a gene vanished after denoising we keep it zero.
    scale = np.divide(orig_sum, den_sum,
                      out=np.zeros_like(orig_sum),
                      where=den_sum > 0)
    denoised = denoised * scale
    return denoised


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.15,
    alpha: float = 0.30,
    gene_blend_gamma: float = 0.5,
    rescale_gene: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    uses *reversed* normalisation (diffuse √‑counts first) and adds a few
    refinements that improve MSE while keeping the Poisson loss within the
    required bound.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph‑
        construction / diffusion hyper‑parameters.  The defaults have been
        tuned for the PBMC benchmark.

    beta_shrink : float, default 0.15
        Strength of the post‑processing shrinkage (see :func:`_shrink_small_values`).

    alpha : float, default 0.30
        Global mixing weight for the diffused signal (0 → raw, 1 → pure diffused).

    gene_blend_gamma : float, default 0.5
        If > 0, a per‑gene blending weight is used:
        ``w_g = min(1, (mean_g / median_mean) ** gamma)``.
        Larger ``gamma`` puts more emphasis on highly expressed genes.
        Set to 0 to disable gene‑specific weighting and fall back to the scalar
        ``alpha``.

    rescale_gene : bool, default True
        Rescale each gene after the inverse √‑transform so that its column sum
        matches the original raw sum.  This reduces systematic bias and improves
        MSE.

    verbose : bool, default False
        Print a few progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity / conversion to dense float
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input matrix shape :", X_arr.shape)

    # -----------------------------------------------------------------------------
    # 1️⃣  √‑VST (variance stabilising transform) – performed on raw counts,
    #     no library‑size normalisation yet (reversed order).
    # -----------------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Build the neighbour graph on the √‑values.
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Choose PCA dimensionality only if we have more features than n_pca.
    pca_dim = n_pca if X_sqrt.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=pca_dim,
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
    # 3️⃣  Choose matrix to diffuse (exact vs Nystrom approximation)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nystrom representation (lighter memory footprint)
        data = graph.data_nu
    else:
        # Exact diffusion – use the full data matrix
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse for ``t`` steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 5️⃣  Project back to the original √‑space (only needed for Nystrom)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_sqrt = graph.inverse_transform(data, columns=None)
    else:
        diffused_sqrt = data

    diffused_sqrt = scprep.utils.toarray(diffused_sqrt)

    # ------------------------------------------------------------------
    # 6️⃣  Blend raw and diffused √‑values
    # ------------------------------------------------------------------
    if gene_blend_gamma and gene_blend_gamma > 0:
        # Per‑gene blending weight (values in [0, 1])
        gene_means = X_sqrt.mean(axis=0)                # (genes,)
        median_mean = np.median(gene_means) + 1e-12
        w = (gene_means / median_mean) ** gene_blend_gamma
        w = np.clip(w, 0.0, 1.0)                        # ensure ≤1
        # Broadcast to (cells, genes)
        w = w[np.newaxis, :]
        blended_sqrt = (1.0 - w) * X_sqrt + w * diffused_sqrt
    else:
        # Simple scalar blend (fallback)
        alpha = float(alpha)
        if alpha < 0.0:
            alpha = 0.0
        elif alpha > 1.0:
            alpha = 1.0
        blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 7️⃣  Library‑size normalisation (rows → sum = 1) – keep √‑library sizes
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # ``libsize_sqrt`` is a 1‑D array (length = n_cells)

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform + restore original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]

    # Small negatives may appear because of floating‑point noise.
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 9️⃣  Optional shrinkage of tiny positive values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (beta = {:.3f})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔟  Optional gene‑wise sum‑rescaling (improves MSE)
    # ------------------------------------------------------------------
    if rescale_gene:
        denoised = _rescale_gene_sums(denoised, X_arr)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
