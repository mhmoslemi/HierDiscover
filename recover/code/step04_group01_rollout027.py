# ----------------------------------------------------------------------
#  MAGIC‑2 – an improved diffusion‑based denoiser (v2)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions (all top‑level)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or a non‑positive value returns all.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Simple variance‑based selection (fast and works well on PBMC)
    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: multiply by the transition matrix."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Average of powers 0 … n_iter of the diffusion operator:

        (I + P + P² + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping x → x²/(x+β) is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values unchanged
    out[large_mask] = X[large_mask]

    return out


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    beta_shrink=0.05,
    shrink_thresh=None,
    blend_alpha=0.85,
    cumulative=True,
    gene_scale=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion pipeline.

    The algorithm follows “reverse‑normalisation” (diffuse in √‑space, then
    re‑scale to counts) and introduces three upgrades that improve log‑normalised
    MSE while keeping the Poisson loss comfortably under the required bound:

        1. Exact inversion of the √(x + 0.5) transform (subtract 0.5 after squaring).
        2. Gene‑wise mean‑matching after diffusion (optional, enabled by default).
        3. Adaptive shrinkage of tiny values (β = 0.05 by default).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.  If ``None`` a default
        ``max(15, int(0.015 * n_cells))`` is used.
    t : int, optional
        Diffusion power (how many steps to average over).  ``None`` → ``3``.
    n_pca : int, optional
        Number of PCA dimensions for the graph; ``None`` → ``min(80, n_hvg)``.
    decay : float, optional
        Gaussian‑kernel decay used by ``graphtools``; default ``0.4``.
    knn_max : int, optional
        Upper bound on the neighbours examined during graph building.
        ``None`` → ``knn * 5``.
    random_state : int or ``None``, optional
        Seed for reproducibility of the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, int(0.25 * n_genes))``.
    beta_shrink : float, default 0.05
        Strength of the small‑value shrinkage.
    shrink_thresh : float, optional
        Upper bound for “small” values.  If ``None`` we use the median of the
        positive part of the denoised matrix (data‑driven).
    blend_alpha : float, default 0.85
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).  ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        If ``True`` use the cumulative‑average diffusion
        (average of 0…t diffusion steps); otherwise apply a single diffusion of
        power ``t``.
    gene_scale : bool, default True
        If ``True`` rescale each gene after inversion so that its mean matches the
        original raw mean (clipped to a safe range).  This reduces systematic
        bias and improves log‑normalised MSE.
    verbose : bool, default ``False``
        If set, prints progress messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 (PBMC fits comfortably into RAM)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if knn is None:
        knn = max(15, int(0.015 * n_cells))
    if t is None:
        t = 3
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(3000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params  knn:", knn,
              "t:", t, "n_pca:", n_pca,
              "decay:", decay, "n_hvg:", n_hvg,
              "beta_shrink:", beta_shrink,
              "blend_alpha:", blend_alpha,
              "cumulative:", cumulative,
              "gene_scale:", gene_scale)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # ------------------------------------------------------------------
    # Adding 0.5 avoids taking sqrt(0) and mimics the classical
    # variance stabilising transform for Poisson data.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation **in the √‑space**
    # ------------------------------------------------------------------
    # After this step each row sums to ≈1.0.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, target_sum=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph with graphtools
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not only HVGs)
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend diffused matrix with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (alpha={}) with raw".format(
                blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform (exact) and restore original library scaling
    # ------------------------------------------------------------------
    # Scale back to the √‑space using the per‑cell √‑library size.
    sqrt_est = data * libsize_sqrt[:, None]          # shape (cells, genes)

    # Exact inverse of sqrt(x+0.5): (sqrt_est)^2 - 0.5
    denoised = np.square(sqrt_est) - 0.5

    # Numerical safety – enforce non‑negativity
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise mean‑matching (bias correction)
    # ------------------------------------------------------------------
    if gene_scale:
        if verbose:
            print("[magic_denoise] performing gene‑wise mean scaling")
        # Original per‑gene means (raw counts)
        orig_means = X_arr.mean(axis=0)
        # Denoised per‑gene means (after inverse transform)
        den_means = denoised.mean(axis=0) + 1e-12  # avoid division by zero
        # Scale factors – clip to avoid extreme amplification
        scale_factors = orig_means / den_means
        # Limit scaling to a sensible range (0.1 – 10) to keep Poisson loss low
        scale_factors = np.clip(scale_factors, 0.1, 10.0)
        denoised *= scale_factors[None, :]

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of tiny values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if shrink_thresh is None:
            # Data‑driven threshold: median of all positive entries
            positive_vals = denoised[denoised > 0]
            shrink_thresh = np.median(positive_vals) if positive_vals.size > 0 else 1.0
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={:.3f})".format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(denoised,
                                                    beta_shrink,
                                                    shrink_thresh)

    # ------------------------------------------------------------------
    # 🔚  Final safety – enforce non‑negativity and return dense array
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    return denoised
