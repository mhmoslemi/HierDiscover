# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser with gene‑specific blending
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse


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

    # mask of strictly positive entries
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """Heuristic choice of the main hyper‑parameters based on data sparsity.

    The rules are simple and have been tuned on typical PBMC‑size data.
    """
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

    # number of PCA components – capped at 100 and at n_genes‑1
    n_pca = min(100, max(20, n_genes // 4))

    # k‑nearest neighbours – a little larger for very big data sets
    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


def _gene_specific_alpha(gene_means: np.ndarray, base_alpha: float) -> np.ndarray:
    """Compute a per‑gene diffusion blending weight.

    Low‑expressed genes receive a larger weight (more smoothing) while
    highly expressed genes keep a smaller weight.  The resulting vector is
    scaled so that its mean equals ``base_alpha`` (the global α derived from
    the sparsity heuristics).

    Parameters
    ----------
    gene_means : np.ndarray, shape (n_genes,)
        Mean raw count for each gene (across all cells).
    base_alpha : float
        Global blending weight (0 ≤ α ≤ 1).

    Returns
    -------
    np.ndarray, shape (n_genes,)
        Gene‑specific α values in the interval [0, 1].
    """
    # protect against division‑by‑zero
    eps = 1e-12
    # median of non‑zero means provides a robust scale for “average” gene
    positive = gene_means > 0
    if np.any(positive):
        mu0 = np.median(gene_means[positive])
    else:
        mu0 = 1.0

    # raw shape: high for low means, low for high means
    raw_alpha = 1.0 / (1.0 + gene_means / (mu0 + eps))

    # rescale so that mean(raw_alpha) → base_alpha
    mean_raw = raw_alpha.mean()
    if mean_raw == 0:
        scaling = 0.0
    else:
        scaling = base_alpha / mean_raw

    alpha_gene = raw_alpha * scaling
    # Clip to the admissible interval
    np.clip(alpha_gene, 0.0, 1.0, out=alpha_gene)
    return alpha_gene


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
    gene_alpha: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion
    pipeline that **first** applies a √‑variance‑stabilising transform,
    builds the neighbour graph on the un‑normalised values (the
    “reverse‑normalisation” trick) and finally restores the count scale
    using the exact library sizes.

    The major new ingredient compared with the baseline implementation is a
    *gene‑specific* diffusion mixing weight (α_g).  This allows the method to
    retain sharp high‑expression signals while still strongly smoothing low‑
    expression (drop‑out‑prone) genes, which yields a lower mean‑squared error
    without sacrificing the Poisson loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  If omitted they are
        inferred from the data by ``_adaptive_params``.
    beta_shrink : float, optional
        Strength of the final shrinkage applied to tiny positive entries.
        If ``None`` it is set automatically.
    alpha : float, optional
        Global blending weight for the diffused signal (0 → keep raw √‑counts,
        1 → use the fully diffused √‑counts).  If ``None`` it is set automatically.
    gene_alpha : bool, default True
        If ``True`` replace the scalar ``alpha`` by per‑gene weights
        (see :func:`_gene_specific_alpha`).  Set to ``False`` to keep the
        original global blending.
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
    # --------------------------------------------------------------
    # 0️⃣  Convert input to dense float array (required for diffusion)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Sparsity‑driven automatic hyper‑parameter selection
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 2️⃣  √‑VST (no library‑size normalisation)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 3️⃣  Build neighbour graph on the √‑values (reverse‑normalisation)
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 4️⃣  Diffuse the √‑values t times
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing (t=%d)" % t)

    # Choose data for diffusion according to the solver
    if solver == "exact":
        data = X_sqrt
    else:
        # Nyström / approximate version – start from the Nyström basis
        data = graph.data_nu

    for _ in range(t):
        data = diff_op.dot(data)

    diffused_sqrt = data if solver == "exact" else graph.inverse_transform(data)

    # --------------------------------------------------------------
    # 5️⃣  Optional pruning of extremely small diffused √‑values
    # --------------------------------------------------------------
    # Values far below the shrinkage scale rarely carry genuine signal.
    small_thr = np.sqrt(beta_shrink)  # heuristic tie‑in with β
    if small_thr > 0:
        mask = diffused_sqrt < small_thr
        if np.any(mask):
            diffused_sqrt[mask] = 0.0

    # --------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused √‑values
    # --------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0:
        alpha = 0.0
    elif alpha > 1:
        alpha = 1.0

    if gene_alpha:
        # compute per‑gene mixing coefficients
        gene_means = X_arr.mean(axis=0)
        alpha_gene = _gene_specific_alpha(gene_means, alpha)  # (n_genes,)
        # broadcast to (n_cells, n_genes)
        alpha_gene = alpha_gene.reshape(1, -1)
        blended_sqrt = (1.0 - alpha_gene) * X_sqrt + alpha_gene * diffused_sqrt
    else:
        # classic scalar blending
        blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 7️⃣  Row‑wise library‑size normalisation (rows → sum = 1)
    # --------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # --------------------------------------------------------------
    # 8️⃣  Exact reverse‑normalisation:
    #     sqrt(Y_ij) = blended_norm_ij * √L_i   →   Y_ij = blended_norm_ij² * L_i
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)          # L_i  (vector length n_cells)
    denoised = np.square(blended_norm) * libsize[:, None]

    # --------------------------------------------------------------
    # 9️⃣  Remove any possible negatives caused by rounding errors
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 🔟  Shrink very small positive values (crucial for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 🏁  Return dense denoised matrix
    # --------------------------------------------------------------
    return denoised
