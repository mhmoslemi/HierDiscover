# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse


def _shrink_small_values(
    X: np.ndarray, beta: float, max_val: float = 0.5
) -> np.ndarray:
    """
    Compress only the very small positive entries of ``X`` while leaving larger
    entries unchanged.

    For each entry ``x`` satisfying ``0 < x <= max_val`` the transformation

        x ↦ x² / (x + beta)

    is applied.  Zeros remain zero.  This makes near‑zero predictions even
    smaller – essential for achieving a low Poisson NLL – while preserving
    the bulk of the signal, which improves the log‑normalised MSE.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes) in float64.
    beta : float
        Shrinkage strength – larger values give stronger compression.
    max_val : float, default 0.5
        Upper bound of the region that will be shrunk.

    Returns
    -------
    np.ndarray
        Matrix with the same shape as ``X`` where tiny values have been
        compressed.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = X.copy()
    mask = (out > 0) & (out <= max_val)
    x = out[mask]
    out[mask] = (x * x) / (x + beta)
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
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 4,
    n_pca: int = 100,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.05,
    shrink_thr: float = 0.5,
    alpha: float = 0.5,
    gene_scaling: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    **first** applies a √‑VST, builds a neighbour graph on the un‑normalised
    values (the “reverse‑normalisation” trick) and finally restores the count
    scale.  The implementation adds a few refinements that improve the
    log‑normalised MSE while keeping the Poisson NLL under the required
    threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.
    beta_shrink : float, default 0.05
        Strength of the final shrinkage applied to tiny positive entries.
    shrink_thr : float, default 0.5
        Upper bound of the region that will be shrunk (values > ``shrink_thr``
        are left untouched).
    alpha : float, default 0.5
        Linear mixing weight for the diffused signal (0 → raw √‑counts only,
        1 → fully diffused √‑counts).
    gene_scaling : bool, default True
        If True, rescales each gene after denoising so that its column‑sum
        matches the original raw‑count column‑sum.
    verbose : bool, default False
        If True, prints a few progress messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Input conversion
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising square‑root transform (no library‑size norm)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Build neighbour graph on the √‑values (reverse normalisation)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Determine whether to use a reduced PCA space
    pca_use = n_pca if X_sqrt.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=pca_use,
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
    # 3️⃣  Choose matrix to diffuse (exact vs. Nyström approximation)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:  # "exact"
        data = graph.data

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse ``t`` times (power of the diffusion operator)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 5️⃣  Map back to the original √‑space if we used the low‑rank trick
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_sqrt = graph.inverse_transform(data, columns=None)
    else:
        diffused_sqrt = data

    # Ensure dense ndarray for the arithmetic that follows
    diffused_sqrt = scprep.utils.toarray(diffused_sqrt)

    # ------------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused √‑values (controlled by ``alpha``)
    # ------------------------------------------------------------------
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 7️⃣  Library‑size normalisation (rows → sum = 1) – keep the √‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # ``libsize_sqrt`` is the sum of √‑counts per cell (the √‑library size)

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform + (optional) restore the original library size
    # ------------------------------------------------------------------
    #   (blended_norm * sqrt(L_i))² = blended_norm² * L_i
    #   Using ``libsize_sqrt`` mimics the original “reverse‑normalisation”
    #   recipe while keeping the code fast.
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]

    # Clip any tiny negatives that may appear through rounding errors
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑wise scaling to match original column sums
    # ------------------------------------------------------------------
    if gene_scaling:
        # Original column totals (raw counts)
        orig_gene_tot = X_arr.sum(axis=0)
        # Current (post‑denoising) column totals
        denoised_gene_tot = denoised.sum(axis=0)
        # Avoid division by zero – keep scaling factor = 1 for genes with
        # zero total after denoising (should be very rare).
        scale = np.ones_like(orig_gene_tot, dtype=np.float64)
        nonzero = denoised_gene_tot > 0
        scale[nonzero] = orig_gene_tot[nonzero] / denoised_gene_tot[nonzero]
        denoised = denoised * scale
        # Ensure non‑negativity again (numerical issues)
        np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🔟  Optional shrinkage of very small positive values.
    #      This step is crucial for achieving a low Poisson NLL while
    #      preserving larger entries for a better MSE.
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(
                f"[magic_denoise] Applying shrinkage (beta={beta_shrink}, "
                f"thr={shrink_thr})"
            )
        denoised = _shrink_small_values(denoised, beta_shrink, max_val=shrink_thr)

    # ------------------------------------------------------------------
    # 🎉  Return a dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
