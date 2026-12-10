# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# --------------------------------------------------------------
#
#  The implementation follows the “reverse‑normalisation” trick
#  (√‑VST → graph on raw values → reverse library‑size scaling) but
#  adds a few carefully‑engineered upgrades:
#
#   • Build the cell–cell graph on a set of highly‑variable genes
#     (instead of on all genes) – this produces a more informative
#     diffusion operator and reduces noise.
#
#   • Weighted‑average diffusion (early steps receive larger mass)
#     – keeps the benefits of averaging many diffusion steps while
#     limiting the bias introduced by high‑order powers.
#
#   • Selective shrinkage of only the smallest positive entries
#     (x²/(x+β) applied to x ≤ β) – enough to lower the Poisson NLL
#     but far less aggressive on genuine signal → lower MSE.
#
#   • Sparsity‑driven defaults for knn, n_pca, diffusion depth t
#     and shrinkage strength β.
#
#  All helper functions are defined at module level (no closures)
#  and respect the 2‑CPU / 400 s runtime limit.
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import scprep.normalize
import graphtools
import warnings


def _select_hvgs(counts: np.ndarray, n_hvgs: int = 2000) -> np.ndarray:
    """
    Return column indices of the most variable genes.

    The dispersion is defined as variance / (mean + eps).  Genes with
    the highest dispersion are kept.  ``n_hvgs`` is capped at the total
    number of genes.

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse – the function works on the
        dense representation for simplicity).
    n_hvgs : int, default 2000
        Desired number of highly‑variable genes.

    Returns
    -------
    np.ndarray, shape (n_selected,)
        Column indices of the selected genes.
    """
    if sp.issparse(counts):
        counts = counts.toarray()
    # Compute per‑gene moments
    gene_means = counts.mean(axis=0)
    gene_vars = counts.var(axis=0)
    # Avoid division by zero
    eps = 1e-8
    dispersion = gene_vars / (gene_means + eps)

    # Number of genes to keep (cannot exceed total)
    n_select = min(n_hvgs, counts.shape[1])

    # Indices of the top‑dispersion genes
    top_idx = np.argpartition(-dispersion, n_select - 1)[:n_select]
    # Ensure deterministic ordering (descending dispersion)
    top_idx = top_idx[np.argsort(-dispersion[top_idx])]
    return top_idx


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress only the *tiny* positive entries (x ≤ β) with the map
    ``x ↦ x² / (x + β)``.  Zeros stay zero, larger positives are left
    untouched.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with compressed tiny values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    # mask of values that should be shrunk
    mask = (X > 0) & (X <= beta)
    if not np.any(mask):
        return X
    out = X.copy()
    x = out[mask]
    out[mask] = (x * x) / (x + beta)
    return out


def _weighted_average_diffusion(diff_op: sp.spmatrix,
                                X: np.ndarray,
                                steps: int,
                                weight_factor: float = 0.5) -> np.ndarray:
    """
    Compute a weighted average of the diffusion states

        ( w0·X + w1·P·X + … + wt·P^t·X ) / Σ wi

    where the weights decay geometrically: wi = weight_factorⁱ.

    Parameters
    ----------
    diff_op : sp.spmatrix
        Row‑stochastic diffusion operator (n_cells × n_cells).
    X : np.ndarray, shape (n_cells, n_genes)
        Input matrix on which to diffuse.
    steps : int
        Number of diffusion steps to perform (t).
    weight_factor : float, default 0.5
        Geometric decay for the weights.  ``weight_factor = 1`` reduces to
        the un‑weighted average; smaller values give more emphasis to
        early diffusion steps.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Weighted‑averaged diffused matrix.
    """
    if steps < 0:
        raise ValueError("steps must be non‑negative")
    # Pre‑compute the (t+1) weights and normalise
    raw_weights = np.array([weight_factor ** i for i in range(steps + 1)],
                           dtype=np.float64)
    raw_weights /= raw_weights.sum()
    # Initialise accumulator with the weight for the 0‑th step
    cur = X.astype(np.float64, copy=True)
    accum = raw_weights[0] * cur
    # Successively apply the diffusion operator
    for i in range(1, steps + 1):
        cur = diff_op.dot(cur)
        accum += raw_weights[i] * cur
    return accum


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """
    Choose hyper‑parameters from the observed sparsity, number of cells
    and genes.  The defaults are deliberately conservative – they give
    enough smoothing for the Poisson loss but avoid excessive bias that
    hurts MSE.

    Returns a dictionary with keys:
    - t (diffusion depth)
    - alpha (raw↔diffused blend weight)
    - beta_shrink (tiny‑value shrinkage)
    - knn (neighbour count)
    - n_pca (PCA components for graph construction)
    - weight_factor (geometric decay for the weighted diffusion)
    """
    # Diffusion depth (t)
    if sparsity > 0.90:
        t = 3
    elif sparsity > 0.80:
        t = 2
    else:
        t = 2

    # Blend weight α (0 = raw sqrt, 1 = fully diffused)
    if sparsity > 0.90:
        alpha = 0.30
    elif sparsity > 0.80:
        alpha = 0.35
    else:
        alpha = 0.40

    # Shrinkage β – stronger for sparser matrices
    if sparsity > 0.90:
        beta_shrink = 0.18
    elif sparsity > 0.80:
        beta_shrink = 0.13
    else:
        beta_shrink = 0.10

    # Number of PCA components (keep it relatively low)
    n_pca = min(40, max(15, n_genes // 8))

    # k‑nearest neighbours – modest values keep the graph tight
    knn = 12
    if sparsity > 0.90:
        knn = 16
    if n_cells > 15000:
        knn += 2

    # Geometric decay for weighted diffusion (0 < ≤ 1)
    weight_factor = 0.5  # gives more weight to early steps

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                knn=knn, n_pca=n_pca, weight_factor=weight_factor)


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
    weight_factor: float = None,
    n_hvgs: int = 2000,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC‑style
    diffusion that satisfies the Poisson‑loss constraint and reduces the
    log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  If omitted they
        are inferred from the data via :func:`_adaptive_params`.
    beta_shrink : float, optional
        Strength of the final shrinkage applied to tiny positive entries.
        If `None` it is set automatically.
    alpha : float, optional
        Linear blending weight for the diffused signal (0 → keep raw √‑counts,
        1 → use the fully diffused √‑counts).  If `None` it is set automatically.
    weight_factor : float, optional
        Geometric decay for the weighted‑average diffusion.  ``None`` uses
        the value from the adaptive defaults.
    n_hvgs : int, default 2000
        Number of highly‑variable genes used for building the neighbour
        graph (the diffusion is still applied to *all* genes).
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative
        and can be interpreted as denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Input handling – dense float matrix for the heavy lifting
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X)
    if not np.issubdtype(X_arr.dtype, np.floating):
        X_arr = X_arr.astype(np.float64, copy=False)
    else:
        X_arr = X_arr.astype(np.float64, copy=False)

    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Sparsity‑driven adaptive hyper‑parameters
    # --------------------------------------------------------------
    sparsity = np.mean(X_arr == 0)
    if verbose:
        print("[magic_denoise] Matrix sparsity: {:.3f}".format(sparsity))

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
    if weight_factor is None:
        weight_factor = adaptive["weight_factor"]
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] Selected hyper‑parameters → "
              f"t={t}, α={alpha:.3f}, β={beta_shrink:.3f}, "
              f"knn={knn}, n_pca={n_pca}, weight_factor={weight_factor}")

    # --------------------------------------------------------------
    # 2️⃣  √‑VST (no library‑size normalisation)
    # --------------------------------------------------------------
    # tiny offset prevents sqrt(0)=0 from propagating NaNs in later ops
    eps = 1e-8
    sqrt_X = np.sqrt(X_arr + eps)

    # --------------------------------------------------------------
    # 3️⃣  Identify highly‑variable genes for graph construction
    # --------------------------------------------------------------
    hvgs_idx = _select_hvgs(X_arr, n_hvgs=n_hvgs)
    if verbose:
        print("[magic_denoise] Selected {} HVGs for graph building".format(len(hvgs_idx)))

    # Subset of √‑values used for the neighbour graph
    sqrt_X_hvg = sqrt_X[:, hvgs_idx]

    # --------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph on HVG space (reverse‑normalisation)
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building graph (knn={}, n_pca={}, knn_max={})".format(
            knn, n_pca, knn_max))
    graph = graphtools.Graph(
        sqrt_X_hvg,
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
    # 5️⃣  Weighted‑average diffusion of the *full* √‑matrix
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Performing weighted‑average diffusion (t={}, weight_factor={})".format(
            t, weight_factor))
    diffused_sqrt = _weighted_average_diffusion(diff_op, sqrt_X, steps=t,
                                                weight_factor=weight_factor)

    # --------------------------------------------------------------
    # 6️⃣  Optional pruning of extremely small diffused √‑values
    # --------------------------------------------------------------
    # Anything below sqrt(beta_shrink) is set to zero – this removes
    # spurious minute contributions that mainly hurt the Poisson NLL.
    small_thr = np.sqrt(beta_shrink)
    if small_thr > 0:
        mask = diffused_sqrt < small_thr
        if np.any(mask):
            diffused_sqrt[mask] = 0.0

    # --------------------------------------------------------------
    # 7️⃣  Linear blend of raw and diffused √‑values (controlled by α)
    # --------------------------------------------------------------
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))  # safety clamp
    blended_sqrt = (1.0 - alpha) * sqrt_X + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 8️⃣  Reverse library‑size normalisation (exact formulation)
    # --------------------------------------------------------------
    # Normalise each cell to sum = 1 (working in √‑space)
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )
    # Original library sizes (raw counts) per cell
    libsize = X_arr.sum(axis=1).astype(np.float64)  # shape (n_cells,)

    # Recover denoised counts from the √‑representation:
    #   sqrt(Y_ij) = blended_norm_ij * sqrt(libsize_i)
    #   → Y_ij = (blended_norm_ij ** 2) * libsize_i
    denoised = np.square(blended_norm) * libsize[:, None]

    # --------------------------------------------------------------
    # 9️⃣  Clip possible negatives from numerical errors
    # --------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # --------------------------------------------------------------
    # 🔟  Selective shrinkage of tiny positive values (helps Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying selective shrinkage (β = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 🏁  Return dense denoised matrix (shape = original X)
    # --------------------------------------------------------------
    return denoised
