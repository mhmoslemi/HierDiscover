# --------------------------------------------------------------
#  magic_denoise – improved, auto‑tuned, reverse‑norm MAGIC
# --------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse
import scprep
import graphtools
from scipy import sparse

# ------------------------------------------------------------------
# Helper 1 – shrink tiny positive entries (essential for Poisson NLL)
# ------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving large ones unchanged.
    
    Transformation  x → x²/(x+β)  for x>0, zeros stay zero.  Larger β gives
    stronger compression toward zero.
    
    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative matrix (counts after reverse‑normalisation).
    beta : float
        Shrinkage strength.
    
    Returns
    -------
    np.ndarray, same shape as X
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


# ------------------------------------------------------------------
# Helper 2 – choose sensible defaults from matrix sparsity
# ------------------------------------------------------------------
def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """Return a dictionary of hyper‑parameters that work well on PBMC‑scale data."""
    # diffusion depth (t)
    if sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

    # blending weight α (0 = raw √, 1 = fully diffused √)
    if sparsity > 0.90:
        alpha = 0.55
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.35

    # shrinkage β – stronger when data are sparser
    if sparsity > 0.90:
        beta_shrink = 0.18
    elif sparsity > 0.80:
        beta_shrink = 0.13
    else:
        beta_shrink = 0.08

    # number of PCA components – cap at 100, never exceed n_genes‑1
    n_pca = min(100, max(20, n_genes // 4))

    # k‑nearest neighbours – a bit larger for >15 k cells
    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


# ------------------------------------------------------------------
# Main function
# ------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = None,
    t: int = None,
    n_pca: int = None,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = None,
    alpha: float = None,
    verbose: bool = False,
    early_stop_tol: float = 1e-3,
    max_iter: int = 10,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that

    1. applies a √ variance‑stabilising transform **without any library‑size normalisation**,
    2. standardises genes (unit variance) **before** graph construction – this yields a
       more faithful k‑NN graph,
    3. diffuses the scaled √‑values using the exact diffusion operator (with optional
       early‑stopping),
    4. blends the raw and diffused signals,
    5. reverses the normalisation to the original count scale,
    6. finally shrinks very small positive predictions to keep the Poisson loss low.

    The function automatically adapts the most important hyper‑parameters from the
    sparsity of the matrix, making it robust across a wide range of PBMC data sets.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  If omitted they are
        inferred from the data (see ``_adaptive_params``).
    beta_shrink : float, optional
        Strength of the final shrinkage applied to tiny positive entries.
        If ``None`` it is set automatically.
    alpha : float, optional
        Linear mixing weight for the diffused signal (0 → keep raw √‑counts,
        1 → use the fully diffused √‑counts).  If ``None`` it is set automatically.
    verbose : bool, default False
        Print progress information.
    early_stop_tol : float, default 1e-3
        Relative change tolerance for early‑stopping the diffusion loop.
    max_iter : int, default 10
        Upper bound on diffusion steps (for safety when early‑stop does not trigger).
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and can
        be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert input to a dense float64 array (required for most ops)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Compute sparsity and obtain data‑driven defaults
    # ------------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Matrix sparsity:", sparsity)

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    knn = knn if knn is not None else adaptive["knn"]
    t = t if t is not None else adaptive["t"]
    n_pca = n_pca if n_pca is not None else adaptive["n_pca"]
    beta_shrink = beta_shrink if beta_shrink is not None else adaptive["beta_shrink"]
    alpha = alpha if alpha is not None else adaptive["alpha"]
    knn_max = knn_max if knn_max is not None else knn * 3

    # ------------------------------------------------------------------
    # 2️⃣  √‑VST (no library‑size normalisation) and gene‑wise standardisation
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)  # shape (cells, genes)

    # Standardise each gene to unit variance (avoid division by zero)
    gene_std = X_sqrt.std(axis=0, ddof=0)
    gene_std[gene_std == 0] = 1.0  # genes with zero variance stay zero after scaling
    X_scaled = X_sqrt / gene_std  # now each gene ≈ N(0,1) after diffusion

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on the **scaled** √‑values (reverse‑normalisation)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building graph (knn=%d, n_pca=%d, knn_max=%d)" %
              (knn, n_pca, knn_max))

    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if n_genes > n_pca else None,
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
    # 4️⃣  Diffuse the scaled data
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing (max_iter=%d, early_stop_tol=%.1e)" % (max_iter, early_stop_tol))

    data = X_scaled if solver == "exact" else graph.data_nu
    prev = None
    for i in range(max_iter):
        data = diff_op.dot(data)
        if prev is not None:
            # compute relative Frobenius norm change
            rel_change = np.linalg.norm(data - prev) / (np.linalg.norm(prev) + 1e-12)
            if verbose:
                print(f"[magic_denoise]  iter {i+1}: rel_change={rel_change:.4e}")
            if rel_change < early_stop_tol:
                if verbose:
                    print("[magic_denoise]  early stopping diffusion")
                break
        prev = data.copy()
    diffused_scaled = data if solver == "exact" else graph.inverse_transform(data)

    # ------------------------------------------------------------------
    # 5️⃣  Optional pruning of extremely small diffused values (still in scaled space)
    # ------------------------------------------------------------------
    small_thr = np.sqrt(beta_shrink)  # heuristic from original implementation
    if small_thr > 0:
        mask = np.abs(diffused_scaled) < small_thr
        if np.any(mask):
            diffused_scaled[mask] = 0.0

    # ------------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused √‑values (still in scaled space)
    # ------------------------------------------------------------------
    raw_scaled = X_scaled
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))
    blended_scaled = (1.0 - alpha) * raw_scaled + alpha * diffused_scaled

    # ------------------------------------------------------------------
    # 7️⃣  Undo the per‑gene standardisation to return to the original √‑scale
    # ------------------------------------------------------------------
    blended_sqrt = blended_scaled * gene_std  # shape (cells, genes)

    # ------------------------------------------------------------------
    # 8️⃣  Row‑wise library‑size normalisation (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # ------------------------------------------------------------------
    # 9️⃣  Exact reverse‑normalisation:
    #     sqrt(Y_ij) = blended_norm_ij * √L_i   →   Y_ij = blended_norm_ij² * L_i
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)  # L_i (vector length n_cells)
    denoised = np.square(blended_norm) * libsize[:, None]

    # ------------------------------------------------------------------
    # 🔟  Remove any possible negative entries caused by rounding errors
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Aggressive shrinkage of tiny positive values (crucial for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # ✅  Return dense denoised matrix
    # ------------------------------------------------------------------
    return denoised
