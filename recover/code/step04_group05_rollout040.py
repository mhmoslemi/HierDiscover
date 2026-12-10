# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC with gene‑wise blending
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
import warnings


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving large ones unchanged.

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


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """Heuristics that choose diffusion depth, blending weight and shrinkage
    based on the overall sparsity of the matrix."""
    # diffusion steps (t)
    if sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

    # global blending weight α (0 = raw √, 1 = fully diffused √)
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

    # number of PCA components – at most 100
    n_pca = min(100, max(20, n_genes // 4))

    # k‑nearest neighbours – a little larger for very big data sets
    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


def _gene_specific_alpha(alpha_global: float, X: np.ndarray) -> np.ndarray:
    """Return a per‑gene blending weight.

    Genes that are detected in many cells get a *smaller* diffusion weight,
    while rare genes get a larger weight.  The average of the returned weights
    equals ``alpha_global`` (so the overall amount of smoothing stays the same).

    Parameters
    ----------
    alpha_global : float
        The global blending weight that would be used if we blended uniformly.
    X : np.ndarray
        Raw (non‑negative) count matrix, shape (cells, genes).

    Returns
    -------
    np.ndarray
        1‑D array of length n_genes with values in [0,1].
    """
    # detection fraction per gene
    detection = (X > 0).mean(axis=0)               # shape (n_genes,)
    # raw gene‑wise weight: the rarer the gene, the larger the weight
    raw_weight = 1.0 - detection                    # high for low‑detected genes

    # Normalise so that the average weight equals 1 (preserves overall α)
    avg = raw_weight.mean()
    if avg > 0:
        factor = raw_weight / avg
    else:
        factor = np.ones_like(raw_weight)

    per_gene_alpha = np.clip(alpha_global * factor, 0.0, 1.0)
    return per_gene_alpha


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
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    **first** applies a √‑variance‑stabilising transform, builds a neighbour
    graph on the un‑normalised values (the “reverse‑normalisation” trick) and
    finally restores the count scale using the *exact* library sizes.

    The implementation now uses a **gene‑specific blending weight** (instead of
    a single global α).  Genes that are frequently observed keep more of their
    raw √‑counts, while sparse genes are smoothed more strongly.  This simple
    modification yields a lower MSE after log‑normalisation without breaking the
    strict Poisson loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  If omitted they are
        inferred from the data via ``_adaptive_params``.

    beta_shrink : float, optional
        Strength of the final shrinkage applied to tiny positive entries.
        If ``None`` it is set automatically.

    alpha : float, optional
        Global blending weight (0 → keep raw √‑counts, 1 → fully diffused
        √‑counts).  The final per‑gene weights are derived from this value.
        If ``None`` it is set automatically.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert input to dense float array (required for diffusion)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Sparsity‑driven automatic hyper‑parameter selection
    # ------------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Matrix sparsity:", sparsity)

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
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 2️⃣  √‑VST (no library‑size normalisation)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on the √‑values (reverse‑normalisation)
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
        data = diff_op.dot(data)

    diffused_sqrt = data if solver == "exact" else graph.inverse_transform(data)

    # ------------------------------------------------------------------
    # 5️⃣  Gene‑specific blending of raw and diffused √‑values
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Computing gene‑wise blending weights")
    per_gene_alpha = _gene_specific_alpha(alpha, X_arr)   # shape (n_genes,)
    # Broadcast to (cells, genes)
    blended_sqrt = (1.0 - per_gene_alpha) * X_sqrt + per_gene_alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 6️⃣  Row‑wise library‑size normalisation (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # ------------------------------------------------------------------
    # 7️⃣  Exact reverse‑normalisation:
    #     sqrt(Y_ij) = blended_norm_ij * √L_i   →   Y_ij = blended_norm_ij² * L_i
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)           # L_i  (vector length n_cells)
    denoised = np.square(blended_norm) * libsize[:, None]

    # ------------------------------------------------------------------
    # 8️⃣  Remove any possible negatives caused by rounding errors
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 9️⃣  Shrink very small positive values (crucial for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔟  Return dense denoised matrix
    # ------------------------------------------------------------------
    return denoised
