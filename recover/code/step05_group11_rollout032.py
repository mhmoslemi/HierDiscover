# --------------------------------------------------------------
#  Magic‑style denoiser – enhanced with gene scaling & low‑rank
# --------------------------------------------------------------

import numpy as np
import scprep
import scprep.normalize
import graphtools
from scipy import sparse
from sklearn.decomposition import PCA
import warnings


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Apply the x²/(x+β) mapping to all positive entries of ``X``.
    Zeros stay zero.  The operation strongly compresses values that are
    close to zero – this is beneficial for Poisson NLL.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength.

    Returns
    -------
    np.ndarray
        Matrix with the same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """
    Data‑driven heuristics for the diffusion hyper‑parameters.

    Parameters
    ----------
    sparsity : float
        Fraction of zero entries in the raw count matrix.
    n_cells, n_genes : int
        Matrix dimensions.

    Returns
    -------
    dict
        Dictionary with keys ``t``, ``alpha``, ``beta_shrink``,
        ``n_pca``, ``knn``, ``lowrank_components``.
    """
    # ---- diffusion depth (t) ----
    if sparsity > 0.90:
        t = 5
    elif sparsity > 0.80:
        t = 4
    else:
        t = 3

    # ---- blending weight (α) ----
    if sparsity > 0.90:
        alpha = 0.60
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.35

    # ---- shrinkage strength (β) ----
    if sparsity > 0.90:
        beta_shrink = 0.22
    elif sparsity > 0.80:
        beta_shrink = 0.15
    else:
        beta_shrink = 0.09

    # ---- PCA for graph construction ----
    n_pca = min(100, max(20, n_genes // 4))

    # ---- k‑nearest neighbours ----
    knn = 15
    if n_cells > 15000:
        knn = 20
    if sparsity > 0.90:
        knn += 5

    # ---- low‑rank PCA components for post‑diffusion denoising ----
    # aim for ≈5 % of the cells but never more than 50 components
    lowrank_components = max(10, min(50, n_cells // 20))

    return dict(t=t,
                alpha=alpha,
                beta_shrink=beta_shrink,
                n_pca=n_pca,
                knn=knn,
                lowrank_components=lowrank_components)


def _average_diffusion(diff_op: sparse.spmatrix,
                       X: np.ndarray,
                       steps: int) -> np.ndarray:
    """
    Compute the averaged diffusion

        (X + P·X + … + Pᵗ·X) / (t+1)

    where ``P`` is the row‑stochastic diffusion operator.
    This reduces the bias that can be introduced by a single high‑power
    diffusion while still providing strong smoothing.

    Parameters
    ----------
    diff_op : sparse.spmatrix
        Row‑stochastic diffusion operator (n_cells × n_cells).
    X : np.ndarray
        Input matrix (cells × genes).
    steps : int
        Number of diffusion steps ``t``.

    Returns
    -------
    np.ndarray
        Averaged diffused matrix, same shape as ``X``.
    """
    accum = X.astype(np.float64, copy=True)
    cur = X
    for _ in range(steps):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (steps + 1)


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
    lowrank: bool = True,
    lowrank_components: int = None,
    gene_scale: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion.

    The algorithm uses the well‑known “reverse‑normalisation” trick
    (√‑VST → graph on raw values → diffusion → reverse library‑size scaling)
    and adds three refinements:

    * gene‑wise standardisation before graph construction,
    * a low‑rank reconstruction of the normalised diffusion matrix,
    * a two‑stage shrinkage of tiny positive entries.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  If omitted they are
        inferred from the data via :func:`_adaptive_params`.
    beta_shrink : float, optional
        Strength of the final shrinkage.  If ``None`` it is set automatically.
    alpha : float, optional
        Linear blending weight for the diffused signal (0 → keep raw √‑counts,
        1 → use the fully diffused √‑counts).  If ``None`` it is set automatically.
    lowrank : bool, default True
        Whether to perform the low‑rank PCA reconstruction step.
    lowrank_components : int, optional
        Number of PCA components for the low‑rank step.  If ``None`` it is set
        automatically.
    gene_scale : bool, default True
        If True, centre and scale each gene across cells before graph
        construction (the scaling is undone after diffusion).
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
    # 0️⃣  Convert input to dense float array (float32 to reduce memory)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Estimate sparsity and pick (or keep) hyper‑parameters
    # --------------------------------------------------------------
    sparsity = np.mean(X_arr == 0)
    if verbose:
        print("[magic_denoise] Matrix sparsity: {:.4f}".format(sparsity))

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
    if lowrank_components is None:
        lowrank_components = adaptive["lowrank_components"]

    if verbose:
        print("[magic_denoise] Selected parameters → "
              "t: {}, α: {:.3f}, β_shrink: {:.3f}, knn: {}, n_pca: {}, lowrank_k: {}"
              .format(t, alpha, beta_shrink, knn, n_pca, lowrank_components))

    # --------------------------------------------------------------
    # 2️⃣  √‑VST (no library‑size normalisation)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)               # shape (cells, genes)

    # --------------------------------------------------------------
    # 3️⃣  Optional gene‑wise scaling (centering + variance normalisation)
    # --------------------------------------------------------------
    if gene_scale:
        # compute mean / std on the √‑VST matrix
        gene_means = X_sqrt.mean(axis=0, keepdims=True)      # (1, genes)
        gene_stds = X_sqrt.std(axis=0, keepdims=True) + 1e-12  # avoid division by zero
        X_scaled = (X_sqrt - gene_means) / gene_stds
        # Keep the scaling parameters for later undo‑scaling
        scaling_params = (gene_means, gene_stds)
        if verbose:
            print("[magic_denoise] Gene‑wise scaling applied.")
    else:
        X_scaled = X_sqrt
        scaling_params = None

    # --------------------------------------------------------------
    # 4️⃣  Build the neighbour graph on the scaled √‑VST values
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building graph (knn={}, n_pca={}, knn_max={})"
              .format(knn, n_pca, knn_max))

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

    # --------------------------------------------------------------
    # 5️⃣  Averaged diffusion of the (scaled) √‑VST matrix
    # --------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Performing averaged diffusion with t={}".format(t))

    diffused_scaled = _average_diffusion(diff_op, X_scaled, t)   # still scaled

    # --------------------------------------------------------------
    # 6️⃣  Undo gene‑wise scaling (if applied)
    # --------------------------------------------------------------
    if gene_scale:
        gene_means, gene_stds = scaling_params
        diffused_sqrt = diffused_scaled * gene_stds + gene_means
    else:
        diffused_sqrt = diffused_scaled

    # --------------------------------------------------------------
    # 7️⃣  Optional pruning of extremely small diffused √‑values
    # --------------------------------------------------------------
    # The threshold is tied to the shrinkage strength β
    small_thr = np.sqrt(beta_shrink)
    if small_thr > 0:
        mask = diffused_sqrt < small_thr
        if np.any(mask):
            diffused_sqrt[mask] = 0.0
            if verbose:
                print("[magic_denoise] Zero‑ed {} entries below sqrt(β)".format(mask.sum()))

    # --------------------------------------------------------------
    # 8️⃣  Linear blend of raw and diffused √‑values (controlled by α)
    # --------------------------------------------------------------
    # Clamp α to [0, 1] for safety
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # --------------------------------------------------------------
    # 9️⃣  Row‑wise library‑size normalisation (rows → sum = 1)
    # --------------------------------------------------------------
    # This step produces a fractional expression matrix that, after
    # squaring and scaling back by the original library sizes, yields denoised counts.
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )   # shape (cells, genes), rows sum to 1

    # --------------------------------------------------------------
    # 🔟  Optional low‑rank reconstruction (PCA) on the normalised matrix
    # --------------------------------------------------------------
    if lowrank:
        if verbose:
            print("[magic_denoise] Low‑rank reconstruction with PCA (k={})".format(lowrank_components))
        # PCA expects float64 for numerical stability
        blended_norm_f64 = blended_norm.astype(np.float64, copy=False)

        # Centering is performed automatically by sklearn.PCA
        pca = PCA(
            n_components=min(lowrank_components, min(blended_norm_f64.shape) - 1),
            svd_solver="randomized",
            random_state=random_state,
            iterated_power=3,
        )
        projected = pca.fit_transform(blended_norm_f64)
        reconstructed = pca.inverse_transform(projected)

        # Negative values can appear because PCA is not constrained;
        # set them to zero (they are biologically meaningless)
        reconstructed[reconstructed < 0] = 0.0

        # Re‑normalise rows to preserve the exact reverse‑normalisation property
        row_sums = reconstructed.sum(axis=1, keepdims=True)
        # Guard against rows that became all‑zero after reconstruction
        row_sums[row_sums == 0] = 1.0
        blended_norm = reconstructed / row_sums
        # Back to float32 for the rest of the pipeline
        blended_norm = blended_norm.astype(np.float32, copy=False)
    else:
        if verbose:
            print("[magic_denoise] Skipping low‑rank reconstruction step.")

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Reverse‑normalisation to the original library‑size scale
    # --------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64, copy=False)   # original total counts per cell (L_i)
    denoised = np.square(blended_norm) * libsize[:, None]        # shape (cells, genes)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Clip any negative values that may have arisen from rounding
    # --------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Final two‑stage shrinkage of tiny positive values
    # --------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying final shrinkage (β={:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 🏁  Return the denoised count matrix (float64)
    # --------------------------------------------------------------
    return denoised.astype(np.float64, copy=False)
