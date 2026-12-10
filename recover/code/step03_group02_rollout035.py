# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving larger ones unchanged.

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


def _gene_adaptive_alpha(gene_means: np.ndarray,
                         global_alpha: float,
                         alpha_c: float) -> np.ndarray:
    """Return a per‑gene blending weight.

    Low‑mean genes obtain a weight close to ``global_alpha``, high‑mean genes
    are down‑weighted in proportion to their mean expression.

    The functional form is

        w_g = global_alpha * (alpha_c / (gene_mean_g + alpha_c))

    which is guaranteed to lie in ``[0, global_alpha]``.

    Parameters
    ----------
    gene_means : np.ndarray, shape (n_genes,)
        Mean of the (pre‑transform) gene expression across cells.
    global_alpha : float in [0, 1]
        Global mixing factor (identical to the original ``alpha`` argument).
    alpha_c : float > 0
        Scaling constant that determines the transition point between “low” and
        “high” mean genes.

    Returns
    -------
    np.ndarray, shape (n_genes,)
        Per‑gene weights (between 0 and 1).
    """
    # protect against division by zero – alpha_c > 0 always
    denom = gene_means + alpha_c
    w = global_alpha * (alpha_c / denom)
    # numerical safety
    return np.clip(w, 0.0, 1.0)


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
    alpha_c: float = 1.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    (1) applies a √‑VST **before** graph construction (the “reverse‑normalisation”
        trick), and
    (2) blends raw and diffused values with a *per‑gene* weight that favours
        diffusion for low‑expressed genes.

    The routine is deliberately lightweight – it uses only the allowed
    packages, stays well within the 400 s runtime budget on a PBMC‑sized
    matrix (~10 k × 2 k), and returns a dense array of the same shape as ``X``.
    All hyper‑parameters are exposed so they can be tuned further if desired.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (identical to the
        original MAGIC implementation).
    beta_shrink : float, default 0.08
        Strength of the final shrinkage applied to tiny positive entries.
    alpha : float in [0, 1], default 0.40
        Global mixing weight.  ``0`` → keep the raw √‑counts,
        ``1`` → use the fully diffused √‑counts.
    alpha_c : float > 0, default 1.0
        Controls the per‑gene adaptation of ``alpha`` – smaller values make
        the transition between low‑ and high‑mean genes sharper.
    verbose : bool, default False
        If True, print a few progress messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic conversion to dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising square‑root transform (no library‑size normalisation)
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
        data = graph.data_nu  # low‑rank Nystrom representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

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

    diffused_sqrt = scprep.utils.toarray(diffused_sqrt)

    # ------------------------------------------------------------------
    # 6️⃣  Compute per‑gene adaptive blending weights
    # ------------------------------------------------------------------
    # gene means of the raw √‑counts (shape: (n_genes,))
    gene_means = X_sqrt.mean(axis=0)
    # ensure alpha_c > 0 (very small safeguard)
    alpha_c = float(alpha_c) if alpha_c > 0 else 1e-6
    gene_alpha = _gene_adaptive_alpha(gene_means, global_alpha=float(alpha), alpha_c=alpha_c)
    # broadcasting: (n_cells, n_genes) * (n_genes,)
    blended_sqrt = (1.0 - gene_alpha) * X_sqrt + gene_alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 7️⃣  Library‑size normalisation (rows → sum = 1) – keep the √‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # ``libsize_sqrt`` is a 1‑D array (length = n_cells)

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform + (optional) restore the original library size
    # ------------------------------------------------------------------
    #   (blended_norm * sqrt(L_i))² = blended_norm² * L_i
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]

    # Clip any accidental tiny negatives (can arise from rounding)
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 9️⃣  Optional shrinkage of very small positive values.
    #      This step is essential for achieving a low Poisson NLL.
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔚  Return a dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
