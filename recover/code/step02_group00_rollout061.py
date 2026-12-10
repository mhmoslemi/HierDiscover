# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools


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


def _diffuse_data(data, diffusion_op, n_iter):
    """
    Apply the diffusion operator ``diffusion_op`` repeatedly ``n_iter`` times.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diffusion_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps (power of the operator).

    Returns
    -------
    np.ndarray
        Diffused matrix (dense).
    """
    for _ in range(n_iter):
        data = diffusion_op.dot(data)
    return data


def magic_denoise(
    X,
    knn: int = 20,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.20,
    alpha: float = 0.5,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a reversed‑normalisation MAGIC diffusion.

    The algorithm follows the well‑established pipeline:

    1️⃣   √‑VST of raw counts (no library‑size normalisation yet).  
    2️⃣   Build a k‑NN graph on the √‑values.  
    3️⃣   Diffuse the √‑matrix (exact or Nystrom‑approximate).  
    4️⃣   Rescale the diffused √‑matrix so that each cell retains its original
         √‑library size.  
    5️⃣   Linear blend of raw and diffused √‑matrices (``alpha``).  
    6️⃣   Inverse √‑transform (square) and restore the original per‑cell library
         size.  
    7️⃣   Optional shrinkage of tiny positive values (helps the Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph construction / diffusion hyper‑parameters.  Defaults are tuned for
        the PBMC benchmark.

    beta_shrink : float, default 0.20
        Strength of the post‑processing shrinkage.  A larger value compresses
        very small positive entries more aggressively (good for Poisson NLL).

    alpha : float, default 0.5
        Linear mixing weight for the diffused signal (0 → raw, 1 → fully
        diffused).  ``0.5`` yields a balanced trade‑off between denoising and
        preservation of true zeros.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (required for the √‑transform)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  √‑VST (variance‑stabilising transform)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Build the neighbour graph on √‑counts (reversed normalisation)
    # ------------------------------------------------------------------
    n_cells, n_genes = X_sqrt.shape
    if knn_max is None:
        knn_max = knn * 5

    # Choose exact diffusion for very small datasets (more accurate)
    if solver not in {"exact", "approximate"}:
        raise ValueError("solver must be either 'exact' or 'approximate'")
    if solver == "exact" and n_cells <= 3000:
        # force exact mode for small matrices (fast enough)
        chosen_solver = "exact"
    else:
        chosen_solver = solver

    if verbose:
        print(f"[magic_denoise] Building graph (knn={knn}, knn_max={knn_max}, n_pca={n_pca})")
    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diffusion_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 3️⃣  Choose the representation on which diffusion is performed
    # ------------------------------------------------------------------
    if chosen_solver == "exact":
        # ``graph.data`` is the (possibly PCA‑projected) dense representation
        data = scprep.utils.to_array_or_spmatrix(graph.data)
    else:
        # Nyström‑projected data (light‑weight)
        data = graph.data_nu

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse `t` times
    # ------------------------------------------------------------------
    if t > 0:
        if verbose:
            print(f"[magic_denoise] Diffusing for t={t} steps")
        data = _diffuse_data(data, diffusion_op, t)

    # ------------------------------------------------------------------
    # 5️⃣  Bring the diffused data back to the original √‑space
    # ------------------------------------------------------------------
    if chosen_solver == "approximate":
        diffused_sqrt = graph.inverse_transform(data, columns=None)
    else:
        diffused_sqrt = data

    diffused_sqrt = scprep.utils.toarray(diffused_sqrt)

    # ------------------------------------------------------------------
    # 6️⃣  Re‑scale the diffused √‑matrix so each cell has the same √‑library
    #     size as the raw √‑matrix.  This avoids systematic drift of row‑sums
    #     caused by the diffusion operator.
    # ------------------------------------------------------------------
    orig_sqrt_sum = X_sqrt.sum(axis=1, keepdims=True)               # (n_cells, 1)
    diff_sqrt_sum = diffused_sqrt.sum(axis=1, keepdims=True)       # (n_cells, 1)
    # Guard against division by zero (cells with no counts)
    scale_factor = np.where(diff_sqrt_sum > 0,
                            orig_sqrt_sum / diff_sqrt_sum,
                            0.0)
    diffused_sqrt = diffused_sqrt * scale_factor

    # ------------------------------------------------------------------
    # 7️⃣  Linear blend of raw and diffused √‑values
    # ------------------------------------------------------------------
    alpha = float(alpha)
    alpha = np.clip(alpha, 0.0, 1.0)

    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform (square) → back to count‑scale.
    #     Then restore the *original* per‑cell library size.
    # ------------------------------------------------------------------
    denoised = np.square(blended_sqrt)

    # Restore original library size per cell:
    original_libsize = X_arr.sum(axis=1, keepdims=True)            # (n_cells, 1)
    denoised_sum = denoised.sum(axis=1, keepdims=True)            # (n_cells, 1)
    libscale = np.where(denoised_sum > 0,
                        original_libsize / denoised_sum,
                        0.0)
    denoised = denoised * libscale

    # Clip any numerical negatives that may appear
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 9️⃣  Optional shrinkage of tiny positive values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta = {beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔚  Return a dense array of the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
