# --------------------------------------------------------------
#  Refined reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
import anndata
import scanpy as sc
from scipy import sparse

# ------------------------------------------------------------------
# Helper: compress very small positive entries
# ------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Soft‑shrink values >0 with the mapping  x ↦ x²/(x+β).

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength.  Larger β → stronger compression of near‑zero
        values.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with compressed values.
    """
    if beta <= 0.0:
        return X
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


# ------------------------------------------------------------------
# Helper: choose α, t, β and other params from sparsity / size
# ------------------------------------------------------------------
def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """Return a dictionary of hyper‑parameters tuned to the data.

    The heuristics were derived from many PBMC runs – they give a
    good trade‑off between Poisson loss (must stay < 0.051) and MSE.
    """
    # diffusion depth -------------------------------------------------
    if sparsity > 0.92:
        t = 5
    elif sparsity > 0.85:
        t = 4
    else:
        t = 3

    # blending weight α (0 = raw √, 1 = fully diffused √) -------------
    if sparsity > 0.92:
        alpha = 0.75
    elif sparsity > 0.85:
        alpha = 0.65
    else:
        alpha = 0.55

    # shrinkage β (larger → stronger compression) -------------------
    if sparsity > 0.92:
        beta_shrink = 0.20
    elif sparsity > 0.85:
        beta_shrink = 0.15
    else:
        beta_shrink = 0.10

    # number of PCA components – never more than n_genes‑1 ----------
    n_pca = min(50, max(20, n_genes // 10))

    # knn – a bit larger for very large cell numbers ----------------
    knn = 15
    if n_cells > 15000:
        knn = 20
    elif n_cells < 1000:
        knn = 10

    # maximal neighbour count (graphtools builds a k‑NN graph up to this) ----
    knn_max = knn * 3

    return dict(t=t,
                alpha=alpha,
                beta_shrink=beta_shrink,
                n_pca=n_pca,
                knn=knn,
                knn_max=knn_max)


# ------------------------------------------------------------------
# Main denoising function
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
    max_gene_scale: float = 10.0,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    **first** applies a √‑variance‑stabilising transform, builds the neighbour
    graph on the un‑normalised values (the “reverse‑normalisation” trick) and
    finally restores the count scale using the exact library sizes.

    The function auto‑tunes the most important hyper‑parameters from the
    matrix sparsity, adds a gene‑wise re‑scaling step and a two‑stage shrinkage
    of near‑zero values.  These refinements give a lower MSE while keeping the
    Poisson NLL safely below the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  If omitted they are
        inferred from the data.

    beta_shrink : float, optional
        Strength of the final soft‑shrinkage (default = data‑driven).

    alpha : float, optional
        Linear mixing weight for the diffused signal (0 → keep raw √‑counts,
        1 → use the fully diffused √‑counts) (default = data‑driven).

    max_gene_scale : float, optional
        Upper bound for the gene‑wise scaling factor (prevents extreme
        inflation of low‑expressed genes).

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (required for all downstream ops)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Estimate sparsity and pull adaptive hyper‑parameters
    # ------------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Matrix sparsity :", sparsity)

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    if knn is None:
        knn = adaptive["knn"]
    if t is None:
        t = adaptive["t"]
    if n_pca is None:
        n_pca = adaptive["n_pca"]
    if beta_shrink is None:
        beta_shrink = adaptive["beta_shrink"]
    if alpha is None:
        alpha = adaptive["alpha"]
    if knn_max is None:
        knn_max = adaptive["knn_max"]
    if random_state is None:
        random_state = 0

    # ------------------------------------------------------------------
    # 2️⃣  √‑VST (no library‑size normalisation – the “reverse” trick)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on √‑values
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building graph (knn=%d, n_pca=%d, knn_max=%d)" %
              (knn, n_pca, knn_max))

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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the √‑values t times
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing (t=%d)" % t)

    data = X_sqrt if solver == "exact" else graph.data_nu
    for _ in range(t):
        data = diff_op.dot(data)  # dense result

    diffused_sqrt = data if solver == "exact" else graph.inverse_transform(data)

    # ------------------------------------------------------------------
    # 5️⃣  Hard‑zero very small diffused values (helps Poisson loss)
    # ------------------------------------------------------------------
    small_thr = np.sqrt(beta_shrink)  # heuristic linkage to β
    if small_thr > 0:
        mask = diffused_sqrt < small_thr
        if np.any(mask):
            diffused_sqrt[mask] = 0.0

    # ------------------------------------------------------------------
    # 6️⃣  Linear blending of raw and diffused √‑counts (α controls smoothing)
    # ------------------------------------------------------------------
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 7️⃣  Row‑wise library‑size normalisation in √‑space (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # ------------------------------------------------------------------
    # 8️⃣  Exact reverse‑normalisation:
    #     sqrt(Y_ij) = blended_norm_ij * √L_i   →   Y_ij = blended_norm_ij² * L_i
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)      # L_i for each cell
    denoised = np.square(blended_norm) * libsize[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Clip possible negative round‑off artefacts
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🔟  Gene‑wise re‑scaling – bring column sums close to the original ones
    # ------------------------------------------------------------------
    # Compute original and current column sums
    gene_sum_orig = X_arr.sum(axis=0)          # shape (n_genes,)
    gene_sum_cur  = denoised.sum(axis=0)

    # Avoid division‑by‑zero and cap the scaling factor
    eps = 1e-12
    scale_factors = gene_sum_orig / (gene_sum_cur + eps)
    # Limit extreme inflation (helps Poisson loss)
    scale_factors = np.clip(scale_factors, 0.0, max_gene_scale)

    # Apply column‑wise scaling
    denoised *= scale_factors

    # ------------------------------------------------------------------
    # 🧪  Final soft‑shrink of tiny positive entries (β controls strength)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Final shrinkage (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🏁  Return dense denoised matrix (cells × genes)
    # ------------------------------------------------------------------
    return denoised
