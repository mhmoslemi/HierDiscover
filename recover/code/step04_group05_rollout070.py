# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (auto‑tuned)
# --------------------------------------------------------------
import numpy as np
import scprep
import scprep.normalize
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

    # mask of strictly positive entries
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """Choose diffusion depth, blending weight and shrinkage based on sparsity.

    The rules are simple heuristics that work well on typical PBMC‑size data.
    """
    # diffusion steps (t)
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

    # number of PCA components – at most 100, but never more than genes‑1
    n_pca = min(100, max(20, n_genes // 4))

    # k‑nearest neighbours – a little larger for very big data sets
    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


def magic_denoise(
    X,
    knn: int = None,
    t: int = None,
    n_pca: int = None,
    solver: str = "exact",
    decay: float = None,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = None,
    alpha: float = None,
    adaptive_alpha: bool = True,
    gene_alpha_range: float = 0.20,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    **first** applies an Anscombe‐type variance stabilising transform,
    builds a neighbour graph on the un‑normalised values (the “reverse‑normalisation”
    trick) and finally restores the count scale using the exact library sizes.

    The function automatically adapts the most important hyper‑parameters to the
    sparsity of the input, and adds per‑cell / per‑gene adaptive blending,
    which often yields a lower MSE while keeping the Poisson loss comfortably
    below the required threshold.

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
        Base blending weight for the diffused signal (0 → keep raw √‑counts,
        1 → use the fully diffused √‑counts).  If ``None`` it is set automatically.

    adaptive_alpha : bool, default True
        If True, per‑cell blending weights are derived from graph degree.
        Together with the per‑gene weighting (``gene_alpha_range``) this yields
        a cell‑ and gene‑specific blending factor.

    gene_alpha_range : float, default 0.20
        Maximum additional weight given to low‑expressed genes (added to the
        base ``alpha``).  Set to 0 to disable gene‑specific blending.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and can
        be interpreted as denoised (fractional) counts.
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
        base_alpha = adaptive["alpha"]
    else:
        base_alpha = float(alpha)

    if knn_max is None:
        knn_max = knn * 3

    # Decay of the kernel – more aggressive for very sparse data
    if decay is None:
        if sparsity > 0.90:
            decay = 0.5
        elif sparsity > 0.80:
            decay = 0.8
        else:
            decay = 1.0

    # ------------------------------------------------------------------
    # 2️⃣  Anscombe VST (√(x + 3/8))
    # ------------------------------------------------------------------
    offset = 3.0 / 8.0   # 0.375
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on the √‑values (reverse‑normalisation)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building graph (knn=%d, n_pca=%d, knn_max=%d, decay=%.2f)" %
              (knn, n_pca, knn_max, decay))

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
    # 5️⃣  Adaptive blending (cell‑wise + gene‑wise)
    # ------------------------------------------------------------------
    # ---- cell‑wise weighting based on graph degree --------------------
    if adaptive_alpha:
        # degree = number of non‑zero entries in each row of the diffusion operator
        deg = diff_op.getnnz(axis=1) if isinstance(diff_op, sparse.spmatrix) else np.sum(diff_op != 0, axis=1)
        deg_min = deg.min()
        deg_max = deg.max()
        if deg_max > deg_min:
            deg_norm = (deg - deg_min) / (deg_max - deg_min)
        else:
            deg_norm = np.zeros_like(deg, dtype=np.float64)
        # Cells with many neighbours (high degree) receive stronger diffusion
        # Scale between 0.5·α and 1·α
        alpha_cell = base_alpha * (0.5 + 0.5 * deg_norm)
    else:
        alpha_cell = np.full(n_cells, base_alpha, dtype=np.float64)

    # ---- gene‑wise weighting based on mean expression -----------------
    if gene_alpha_range > 0:
        gene_means = X_arr.mean(axis=0)                     # (n_genes,)
        max_mean = gene_means.max()
        if max_mean > 0:
            gene_norm = gene_means / max_mean                # 0 … 1
        else:
            gene_norm = np.zeros_like(gene_means)
        # Lowly expressed genes get up‑to ``gene_alpha_range`` extra weight
        alpha_gene = base_alpha + (1.0 - gene_norm) * gene_alpha_range
        alpha_gene = np.clip(alpha_gene, 0.0, 1.0)
    else:
        alpha_gene = np.full(n_genes, base_alpha, dtype=np.float64)

    # ---- combine the two factors (simple average) --------------------
    alpha_eff = (alpha_cell[:, None] + alpha_gene[None, :]) / 2.0
    np.clip(alpha_eff, 0.0, 1.0, out=alpha_eff)

    # ---- final blended sqrt‑matrix ------------------------------------
    blended_sqrt = (1.0 - alpha_eff) * X_sqrt + alpha_eff * diffused_sqrt

    # ------------------------------------------------------------------
    # 6️⃣  Optional pruning of extremely small values (helps Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        thr = np.sqrt(beta_shrink)   # heuristic tied to the shrinkage strength
        if thr > 0:
            tiny_mask = blended_sqrt < thr
            if np.any(tiny_mask):
                blended_sqrt[tiny_mask] = 0.0

    # ------------------------------------------------------------------
    # 7️⃣  Row‑wise library‑size normalisation (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # ------------------------------------------------------------------
    # 8️⃣  Exact reverse‑normalisation:
    #     sqrt(Y_ij) = blended_norm_ij * √L_i   →   Y_ij = blended_norm_ij² * L_i
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)          # L_i  (vector length n_cells)
    denoised = np.square(blended_norm) * libsize[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Remove any possible negatives caused by rounding errors
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🔟  Shrink very small positive values (crucial for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🏁  Return dense denoised matrix
    # ------------------------------------------------------------------
    return denoised
