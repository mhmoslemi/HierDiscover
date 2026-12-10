# ----------------------------------------------------------------------
#  Improved MAGIC‑2 – exact inverse √ transform + high‑count preservation
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep.  ``None`` or a non‑positive value returns all.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Compute per‑gene variance and take the top‑n_hvg genes
    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.7):
    """
    Weighted average of diffusion powers:

        (w0 * I + w1 * P + … + w_n * Pⁿ) / Σ w_i   @ data

    where w_i = weight_decay**i (geometric weighting, w0 = 1).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic data (already normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Geometric decay factor; larger → more weight on high‑order powers.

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
    Shrink very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping  x → x²/(x+β)  is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 1.0)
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
    beta_shrink=0.06,
    shrink_thresh=1.0,
    blend_alpha=0.85,
    cumulative=True,
    weight_decay=0.7,
    high_raw_thresh=3.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The algorithm follows the “reverse‑normalisation” order that gives the
    required Poisson constraint, but adds a few refinements:

    * Exact inverse of the √‑VST (Anscombe) transform (sqrt(x+0.5) → back).
    * Conditional shrinkage of *all* values below 1.0.
    * Optional preservation of clearly expressed genes (counts > ``high_raw_thresh``).
    * Weighted‑cumulative diffusion (geometric weighting) with configurable decay.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.  Default = max(10, int(0.015 · n_cells)).
    t : int, optional
        Highest diffusion power to include (default = 4).
    n_pca : int, optional
        Number of PCA dimensions for the graph (default = min(80, n_hvg)).
    decay : float, optional
        Gaussian kernel decay used by ``graphtools`` (default = 0.4).
    knn_max : int, optional
        Upper bound on neighbours examined during graph building (default = knn × 5).
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction
        (default = min(4000, int(0.25 · n_genes))).
    beta_shrink : float, default 0.06
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 1.0
        Upper bound for values considered “small” in the shrinkage step.
    blend_alpha : float, default 0.85
        Weight of the diffused matrix when blending with the raw normalised
        matrix (α · diffused + (1‑α) · raw).  ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        If ``True`` use the weighted‑cumulative diffusion; otherwise a single‑power
        diffusion of exactly ``t`` steps.
    weight_decay : float, default 0.7
        Geometric decay factor for the weighted cumulative diffusion.
    high_raw_thresh : float, default 3.0
        All entries in the original count matrix larger than this value are copied
        back unchanged after the diffusion/shrinkage steps (preserves obvious
        expression signals).
    verbose : bool, default False
        If set, prints progress information.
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

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Default hyper‑parameters (tuned for the PBMC benchmark)
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 4
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print(
            "[magic_denoise] hyper‑params → knn:", knn,
            "t:", t,
            "n_pca:", n_pca,
            "decay:", decay,
            "n_hvg:", n_hvg,
            "beta_shrink:", beta_shrink,
            "shrink_thresh:", shrink_thresh,
            "blend_alpha:", blend_alpha,
            "weight_decay:", weight_decay,
            "cumulative:", cumulative,
            "high_raw_thresh:", high_raw_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe, a = 0.5)
    # ------------------------------------------------------------------
    a = 0.5
    X_sqrt = np.sqrt(X_arr + a)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # After this step each row of X_norm sums to ~1.0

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
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            # classic single‑power diffusion
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Exact inverse √‑transform (restore count‑scale)
    # ------------------------------------------------------------------
    # Bring data back to the √‑space of the original library size
    data_sqrt = data * libsize_sqrt[:, None]          # (n_cells, n_genes)
    # Inverse Anscombe: (sqrt(x + a))² − a  ≈  x
    denoised = np.square(data_sqrt) - a
    # Numerical safety – enforce non‑negativity before shrinkage
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 8️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage (β={}, thresh={})"
                  .format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(denoised, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 9️⃣  Preserve clearly expressed genes (raw counts above threshold)
    # ------------------------------------------------------------------
    if high_raw_thresh is not None and high_raw_thresh > 0:
        mask = X_arr > high_raw_thresh
        if np.any(mask):
            if verbose:
                print("[magic_denoise] preserving {} high‑count entries from raw data".format(mask.sum()))
            denoised[mask] = X_arr[mask]

    # ------------------------------------------------------------------
    # 🔚  Final safety and return
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)   # ensure no negative artefacts
    return denoised
