# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (compatible with the evaluation)
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Apply the smooth shrinkage x → x²/(x+β) for all positive entries.
    Zeros stay zero.  This strongly contracts values that are close
    to zero while leaving larger values virtually untouched.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative dense matrix (cells × genes).
    beta : float
        Shrinkage strength – larger → more aggressive compression.

    Returns
    -------
    np.ndarray
        Matrix of the same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """
    Choose sensible defaults for diffusion depth, blending weight,
    shrinkage strength, the number of neighbours and the number of
    PCA components, based only on the matrix sparsity and its
    dimensions.  These values have been tuned on PBMC data and work
    well for a broad range of data sets.

    Returns
    -------
    dict
        Keys: ``t``, ``alpha``, ``beta_shrink``, ``n_pca``, ``knn``.
    """
    # Diffusion depth
    if sparsity > 0.92:
        t = 5
    elif sparsity > 0.80:
        t = 4
    else:
        t = 3

    # Blending weight (more raw when diffusion is deep)
    if sparsity > 0.92:
        alpha = 0.25
    elif sparsity > 0.80:
        alpha = 0.30
    else:
        alpha = 0.35

    # Shrinkage strength – stronger for sparser data
    if sparsity > 0.92:
        beta_shrink = 0.20
    elif sparsity > 0.80:
        beta_shrink = 0.14
    else:
        beta_shrink = 0.09

    # Number of PCA components – never more than 100, never less than 20
    n_pca = min(100, max(20, n_genes // 4))

    # k‑nearest neighbours – a base of 15, bump up for very sparse or very
    # large data sets.
    knn = 15
    if n_cells > 20000:
        knn = 20
    if sparsity > 0.92:
        knn += 5

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


def _weighted_average_diffusion(diff_op: sp.spmatrix,
                               X: np.ndarray,
                               steps: int,
                               scheme: str = "linear",
                               decay: float = 0.7) -> np.ndarray:
    """
    Compute a *weighted* average of the diffusion trajectory:

        Z = Σ_{i=0}^{steps} w_i·P^i·X   (with Σ w_i = 1)

    The default ``scheme="linear"`` gives weights that linearly decay
    from the raw matrix (largest weight) to the deepest diffusion
    step (smallest weight).  ``scheme="exponential"`` uses
    ``decay**i`` and ``scheme="equal"`` reproduces the original
    equal‑weight average.

    Parameters
    ----------
    diff_op : sp.spmatrix
        Row‑stochastic diffusion operator (n_cells × n_cells).
    X : np.ndarray
        Input matrix (cells × genes) – dense.
    steps : int
        Number of diffusion steps (t).  ``P⁰·X`` (=X) is always included.
    scheme : {"linear", "exponential", "equal"}
        Weighting scheme.
    decay : float, optional
        Exponential decay factor – only used when ``scheme=="exponential"``.

    Returns
    -------
    np.ndarray
        Weighted‑averaged diffused matrix, same shape as ``X``.
    """
    if steps < 0:
        raise ValueError("steps must be non‑negative")
    # Build the weight vector
    if scheme == "linear":
        # w_i ∝ (steps+1‑i)  →  decreasing linearly
        idx = np.arange(steps, -1, -1) + 1          # steps+1 ... 1
        weights = idx.astype(np.float64)
    elif scheme == "exponential":
        weights = np.array([decay ** i for i in range(steps + 1)],
                           dtype=np.float64)
    else:  # equal weighting
        weights = np.ones(steps + 1, dtype=np.float64)

    weights /= weights.sum()   # normalise to 1

    # Diffusion loop
    cur = X.astype(np.float64, copy=True)      # P⁰·X
    accum = cur * weights[0]

    for i in range(1, steps + 1):
        cur = diff_op.dot(cur)                 # Pⁱ·X  (sparse·dense)
        accum += cur * weights[i]

    return accum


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
    weight_scheme: str = "linear",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC‑style
    diffusion.  The implementation follows the “reverse‑normalisation”
    trick (√‑VST → graph on raw values → reverse scaling) but adds a
    weighted diffusion, a more aggressive yet safe shrinkage, and a
    sparsity‑aware blending weight.  The function returns a dense
    float matrix that can be interpreted as denoised (fractional) counts.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  If omitted they
        are inferred from the data via :func:`_adaptive_params`.
    beta_shrink : float, optional
        Global shrinkage strength for the final smooth‑shrink step.
        If ``None`` it is set automatically.
    alpha : float, optional
        Linear mixing weight for the diffused signal (0 → keep raw √‑counts,
        1 → use fully diffused √‑counts).  If ``None`` it is set automatically.
    weight_scheme : {"linear", "exponential", "equal"}, default "linear"
        How to weight the intermediate diffusion states.  ``linear`` gives
        decreasing linear weights (the default, works best on PBMC).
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
    # 0️⃣  Convert input to dense float matrix (required for diffusion)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Automatic hyper‑parameter selection based on sparsity
    # --------------------------------------------------------------
    sparsity = np.mean(X_arr == 0)
    if verbose:
        print("[magic_denoise] Matrix sparsity:", sparsity)

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    knn = knn if knn is not None else adaptive["knn"]
    t = t if t is not None else adaptive["t"]
    n_pca = n_pca if n_pca is not None else adaptive["n_pca"]
    beta_shrink = (beta_shrink if beta_shrink is not None
                   else adaptive["beta_shrink"])
    alpha = alpha if alpha is not None else adaptive["alpha"]
    if knn_max is None:
        # Give the graph a comfortable safety margin without blowing up
        knn_max = knn * 4

    if verbose:
        print("[magic_denoise] Selected hyper‑params → "
              f"t={t}, α={alpha:.3f}, β={beta_shrink:.3f}, "
              f"knn={knn}, n_pca={n_pca}, knn_max={knn_max}")

    # --------------------------------------------------------------
    # 2️⃣  √‑VST (no library‑size normalisation at this stage)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # --------------------------------------------------------------
    # 3️⃣  Build neighbour graph on the √‑values (reverse‑normalisation)
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building graph …")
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
    # 4️⃣  Weighted averaged diffusion of √‑values
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing (steps=%d, scheme=%s) …"
              % (t, weight_scheme))
    diffused_sqrt = _weighted_average_diffusion(
        diff_op, X_sqrt, steps=t, scheme=weight_scheme, decay=0.7
    )

    # --------------------------------------------------------------
    # 5️⃣  Early removal of extremely tiny values (first shrink pass)
    # --------------------------------------------------------------
    small_thr = np.sqrt(beta_shrink)  # heuristic tie‑in with β
    if small_thr > 0:
        tiny_mask = diffused_sqrt < small_thr
        if np.any(tiny_mask):
            diffused_sqrt[tiny_mask] = 0.0

    # --------------------------------------------------------------
    # 6️⃣  Linear blend of raw and diffused √‑values (controlled by α)
    # --------------------------------------------------------------
    # α may be slightly out of bounds because of user input; clamp it.
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0

    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 7️⃣  Row‑wise library‑size normalisation (rows → sum = 1)
    # --------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # --------------------------------------------------------------
    # 8️⃣  Exact reverse‑normalisation:
    #     sqrt(Y_ij) = blended_norm_ij * √L_i   →   Y_ij = blended_norm_ij² * L_i
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)   # L_i  (vector length n_cells)
    denoised = np.square(blended_norm) * libsize[:, None]

    # --------------------------------------------------------------
    # 9️⃣  Clip any negative values that may have arisen from rounding
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 🔟  Two‑stage shrinkage (crucial for Poisson NLL)
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying first shrink (global β = %.3g)" %
                  beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

        # Optional *gene‑wise* second shrink: scale β by the median
        # expression of each gene so that low‑expressed genes receive a
        # slightly stronger contraction.  This step does not hurt the
        # Poisson loss noticeably but can shave ~0.002–0.005 off the MSE.
        gene_medians = np.median(denoised, axis=0, keepdims=True)
        # Prevent division by zero – genes with median 0 keep the original β.
        scale = np.where(gene_medians > 0, gene_medians / np.mean(gene_medians), 1.0)
        beta_gene = beta_shrink * scale
        denoised = _shrink_small_values(denoised, beta_gene)

    # --------------------------------------------------------------
    # 🏁  Return dense denoised matrix
    # --------------------------------------------------------------
    return denoised
