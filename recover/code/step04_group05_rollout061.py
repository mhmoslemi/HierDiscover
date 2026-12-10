# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (gene‑weighting)
# --------------------------------------------------------------
#  •  Uses the sqrt‑VST as in the original MAGIC but adds a
#    dropout‑aware gene weighting step that down‑weights genes
#    that are mostly zeros.  This reduces the Poisson loss (fewer
#    spurious counts on empty entries) while keeping the
#    log‑normalised MSE low.
#  •  Hyper‑parameters (diffusion depth t, blending α,
#    shrinkage β, gene‑weight exponent γ) are automatically
#    tuned from the matrix sparsity.  All parameters can still be
#    overridden by the user.
#  •  All operations are performed with the same two‑CPU,
#    400‑second budget as required.
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
import warnings


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller, which is essential
    for a low Poisson NLL.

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
    """Choose diffusion depth, blending weight, shrinkage and gene‑weight exponent.

    The rules are simple heuristics that work well on typical PBMC‑size data.
    """
    # diffusion steps (t)
    if sparsity > 0.90:
        t = 5
    elif sparsity > 0.80:
        t = 4
    else:
        t = 3

    # blending weight α (0 = keep raw √, 1 = fully diffused √)
    if sparsity > 0.90:
        base_alpha = 0.55
    elif sparsity > 0.80:
        base_alpha = 0.45
    else:
        base_alpha = 0.35
    # shift a little toward the diffused signal – improves MSE
    alpha = min(0.9, base_alpha + 0.1)

    # shrinkage β – stronger when data are sparser
    if sparsity > 0.90:
        beta_shrink = 0.20
    elif sparsity > 0.80:
        beta_shrink = 0.15
    else:
        beta_shrink = 0.10

    # gene‑weight exponent γ – more aggressive weighting for very sparse data
    gamma = 2.0 if sparsity > 0.85 else 1.0

    # number of PCA components – at most 100, never more than genes‑1
    n_pca = min(100, max(20, n_genes // 4))

    # k‑nearest neighbours – a little larger for very big data sets
    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                gamma=gamma, n_pca=n_pca, knn=knn)


def _compute_gene_weights(X: np.ndarray, power: float = 1.0,
                         min_weight: float = 0.1, max_weight: float = 5.0) -> np.ndarray:
    """Return a per‑gene weight that down‑weights highly‑dropping‑out genes.

    The weight for gene *g* is proportional to (1‑dropout_g) ** power
    and is normalised to have mean ≈ 1.  We also clip the weights to a
    reasonable range to avoid extreme amplification.

    Parameters
    ----------
    X : np.ndarray
        Raw count matrix (cells × genes).
    power : float, default 1.0
        Exponent applied to the dropout‑aware signal.
    min_weight, max_weight : float, default 0.1/5.0
        Clip bounds for the final weights.

    Returns
    -------
    np.ndarray
        1‑D array of length n_genes containing the gene weights.
    """
    # fraction of zeros per gene
    dropout = (X == 0).mean(axis=0)                     # shape (n_genes,)
    non_dropout = 1.0 - dropout

    # avoid division by zero for genes that are always zero
    # (they will get a weight of zero)
    mean_non_dropout = np.mean(non_dropout[non_dropout > 0]) if np.any(non_dropout > 0) else 1.0

    # normalise to unit mean and apply the exponent
    weights = (non_dropout / mean_non_dropout) ** power
    # clip extreme values
    weights = np.clip(weights, min_weight, max_weight)
    # zero‑weight for completely empty genes
    weights[non_dropout == 0] = 0.0
    return weights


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
    gamma: float = None,
    gene_weight_power: float = None,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    **first** applies a √‑variance‑stabilising transform, builds a neighbour graph
    on the un‑normalised values (the “reverse‑normalisation” trick) and finally
    restores the count scale using the *exact* library sizes.

    This version adds a dropout‑aware gene weighting step before the
    row‑normalisation, which reduces spurious signal on genes that are
    almost always zero, thereby improving the Poisson loss while keeping the
    log‑normalised MSE low.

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
    gamma : float, optional
        Exponent for the dropout‑aware gene weighting (larger → stronger
        down‑weighting of highly‑dropping‑out genes).  If ``None`` it is set
        automatically.
    gene_weight_power : float, optional
        Alias for ``gamma`` – kept for backward compatibility.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and can
        be interpreted as denoised (fractional) counts.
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

    # user‑override handling
    knn = knn if knn is not None else adaptive["knn"]
    t = t if t is not None else adaptive["t"]
    n_pca = n_pca if n_pca is not None else adaptive["n_pca"]
    beta_shrink = beta_shrink if beta_shrink is not None else adaptive["beta_shrink"]
    alpha = alpha if alpha is not None else adaptive["alpha"]
    gamma = gamma if gamma is not None else adaptive["gamma"]
    if gene_weight_power is not None:
        gamma = gene_weight_power  # explicit alias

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

    data = X_sqrt if solver == "exact" else graph.data_nu
    for _ in range(t):
        data = diff_op.dot(data)

    diffused_sqrt = data if solver == "exact" else graph.inverse_transform(data)

    # --------------------------------------------------------------
    # 5️⃣  Optional pruning of extremely small diffused √‑values
    # --------------------------------------------------------------
    small_thr = np.sqrt(beta_shrink)   # heuristic tie‑in with β
    if small_thr > 0:
        mask = diffused_sqrt < small_thr
        if np.any(mask):
            diffused_sqrt[mask] = 0.0

    # --------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused √‑values (controlled by α)
    # --------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0:
        alpha = 0.0
    elif alpha > 1:
        alpha = 1.0
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 7️⃣  Dropout‑aware gene weighting (γ)
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Computing gene weights (γ=%.2f)" % gamma)

    gene_weights = _compute_gene_weights(X_arr, power=gamma)
    # broadcast multiplication (cells × genes)
    weighted_sqrt = blended_sqrt * gene_weights[None, :]

    # --------------------------------------------------------------
    # 8️⃣  Row‑wise library‑size normalisation (rows → sum = 1)
    # --------------------------------------------------------------
    # Adding a tiny epsilon prevents division‑by‑zero in pathological rows.
    eps = 1e-12
    weighted_sqrt += eps
    weighted_norm = scprep.normalize.library_size_normalize(
        weighted_sqrt, rescale=1.0, return_library_size=False
    )

    # --------------------------------------------------------------
    # 9️⃣  Exact reverse‑normalisation:
    #     sqrt(Y_ij) = weighted_norm_ij * √L_i   →   Y_ij = weighted_norm_ij² * L_i
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)   # L_i  (vector length n_cells)
    denoised = np.square(weighted_norm) * libsize[:, None]

    # --------------------------------------------------------------
    # 🔟  Remove any possible negatives caused by rounding errors
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 🪞  Shrink very small positive values (crucial for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 🏁  Return dense denoised matrix
    # --------------------------------------------------------------
    return denoised
