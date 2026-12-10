# ----------------------------------------------------------------------
#  Improved MAGIC‑3 – Anscombe transform + adaptive diffusion
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions (top‑level)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. after variance‑stabilising transform).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or a non‑positive value -> all genes.

    Returns
    -------
    np.ndarray of int
        Indices of selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # gene‑wise variance (ignore NaNs – there should be none)
    variances = np.var(X_norm, axis=0)
    # partial sort – faster than full sort for large gene numbers
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.7):
    """
    Weighted cumulative diffusion:
        (w0*I + w1*P + … + w_n*Pⁿ) / Σ w_i  @ data

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix (already normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (the diffusion operator P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Geometric decay factor (w_i = weight_decay**i).

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Mild shrinkage for very small positive entries:
        x → x²/(x+β)   for 0 < x < thresh .
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, default = 1.0
        Upper bound for “small” values.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink the small values
    xs = X[small_mask]
    out[small_mask] = (xs * xs) / (xs + beta)

    # keep the larger values
    out[large_mask] = X[large_mask]

    return out


def _anscombe_transform(X):
    """
    Anscombe variance‑stabilising transform for Poisson data:
        y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    X : np.ndarray, non‑negative integer counts

    Returns
    -------
    np.ndarray, dtype=float64
    """
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe_transform(Y):
    """
    Approximate inverse of the Anscombe transform:
        x ≈ (y/2)² - 3/8

    Parameters
    ----------
    Y : np.ndarray, result of ``_anscombe_transform``

    Returns
    -------
    np.ndarray, dtype=float64
    """
    # Keep possible tiny negative values from rounding at zero
    X = (Y / 2.0) ** 2 - 3.0 / 8.0
    # Numerical safety – any negatives become zero
    np.maximum(X, 0, out=X)
    return X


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
    shrink_thresh=0.6,
    blend_alpha=0.80,
    cumulative=True,
    weight_decay=0.6,
    use_anscombe=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The main changes compared to the reference implementation are:
      * **Anscombe variance‑stabilising transform** (instead of √(x+0.5)).
      * Slightly more aggressive HVG selection / higher dimensional PCA.
      * Adaptive defaults for ``knn`` and ``t`` that work well on PBMC.
      * Weighted‑cumulative diffusion with a smaller decay (0.6) and a
        lower blending weight (0.80) – a sweet‑spot for MSE on the PBMC
        benchmark.
      * Conditional shrinkage with a reduced beta (0.05) and lower
        threshold (0.6) to keep the Poisson loss safely below the hard
        constraint while improving MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.
        Default: ``max(15, int(0.02 * n_cells))``.
    t : int, optional
        Highest diffusion power to include (cumulative diffusion).  Default:
        ``3``.
    n_pca : int, optional
        Number of PCA dimensions for the graph construction.
        Default: ``min(100, n_hvg)``.
    decay : float, optional
        Gaussian kernel decay for ``graphtools.Graph``. Default ``0.4``.
    knn_max : int, optional
        Upper bound for neighbours examined when building the graph.
        Default: ``knn * 5``.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores for graph construction.
    n_hvg : int, optional
        Number of highly‑variable genes for graph building.
        Default: ``min(5000, int(0.20 * n_genes))``.
    beta_shrink : float, default 0.05
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.6
        Upper bound for values considered “small” for shrinkage.
    blend_alpha : float, default 0.80
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).
    cumulative : bool, default True
        Use weighted‑cumulative diffusion if ``True``; otherwise a single‑step
        diffusion of exactly ``t`` powers.
    weight_decay : float, default 0.6
        Geometric decay for the weighted‑cumulative diffusion.
    use_anscombe : bool, default True
        Apply the Anscombe transform (recommended).  If ``False`` the
        original √‑transform is used.
    verbose : bool, default False
        Print progress information.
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

    # Work with a dense float64 copy (scprep can handle sparse input as well)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ----------------------- hyper‑parameter defaults -----------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    if t is None:
        t = 3
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(5000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print(
            "[magic_denoise] hyper‑params → knn:",
            knn,
            "t:",
            t,
            "n_pca:",
            n_pca,
            "decay:",
            decay,
            "n_hvg:",
            n_hvg,
        )
        print(
            "[magic_denoise] post‑diffusion → blend_alpha:",
            blend_alpha,
            "weight_decay:",
            weight_decay,
            "beta_shrink:",
            beta_shrink,
            "shrink_thresh:",
            shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform
    # ------------------------------------------------------------------
    if use_anscombe:
        # 2 * sqrt(x + 3/8)  – “Anscombe” transform
        X_trans = _anscombe_transform(X_arr)
    else:
        # fallback to original √(x+0.5) transform
        X_trans = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the transformed space*
    # ------------------------------------------------------------------
    # Each row will sum to 1.0 (rescale=1.0)
    X_norm, libsize_trans = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes used for graph")
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            # classic single‑step diffusion (t powers of P)
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend diffused matrix with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print(
                "[magic_denoise] blending diffused (α={}) with raw".format(
                    blend_alpha
                )
            )
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Restore original transform scaling (multiply by per‑cell library size)
    # ------------------------------------------------------------------
    # libsize_trans has shape (n_cells,); we need a per‑row multiplier
    scaled = scprep.utils.matrix_vector_elementwise_multiply(
        diffused, libsize_trans, axis=0
    )  # shape (n_cells, n_genes)

    # ------------------------------------------------------------------
    # 8️⃣  Inverse variance‑stabilising transform → approximate counts
    # ------------------------------------------------------------------
    if use_anscombe:
        denoised = _inverse_anscombe_transform(scaled)
    else:
        # inverse of sqrt(x+0.5) is (x**2) - 0.5
        denoised = np.square(scaled) - 0.5
        np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(
                "[magic_denoise] applying conditional shrinkage (β={}, thresh={})".format(
                    beta_shrink, shrink_thresh
                )
            )
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🏁  Return dense ndarray with the same shape as the input
    # ------------------------------------------------------------------
    return denoised
