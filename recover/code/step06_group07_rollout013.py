# ----------------------------------------------------------------------
#  Improved MAGIC‑2 denoiser (re‑implemented with extra tweaks)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import scprep
import scprep.utils
import graphtools
import warnings

# ----------------------------------------------------------------------
#  Helper functions (all top‑level)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg):
    """
    Dispersion‑based HVG selection (Seurat‑style).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of highly‑variable genes to retain. ``None`` or a non‑positive
        value means “keep all”.

    Returns
    -------
    hvgs : np.ndarray of ints
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Compute gene‑wise mean and variance
    gene_means = X_norm.mean(axis=0)
    gene_vars = X_norm.var(axis=0, ddof=1)

    # Dispersion = variance / mean  (avoid divide‑by‑zero)
    with np.errstate(divide="ignore", invalid="ignore"):
        dispersion = np.where(gene_means > 0, gene_vars / gene_means, 0.0)

    # Bin genes by mean to obtain a mean‑dependent dispersion Z‑score
    n_bins = max(10, int(np.sqrt(X_norm.shape[1])))  # at least 10 bins
    # create bin edges based on quantiles of the means
    bin_edges = np.quantile(gene_means, np.linspace(0, 1, n_bins + 1))
    # ensure unique edges
    bin_edges = np.unique(bin_edges)
    bin_idx = np.digitize(gene_means, bin_edges, right=True) - 1
    # Clip bin indices that fall outside the range
    bin_idx = np.clip(bin_idx, 0, len(bin_edges) - 2)

    # Compute Z‑score within each bin
    disp_z = np.zeros_like(dispersion)
    for b in range(len(bin_edges) - 1):
        mask = bin_idx == b
        if not np.any(mask):
            continue
        vals = dispersion[mask]
        mu = vals.mean()
        sigma = vals.std()
        if sigma > 0:
            disp_z[mask] = (vals - mu) / sigma
        else:
            disp_z[mask] = 0.0

    # Select top n_hvg genes by dispersion Z‑score
    top_idx = np.argpartition(-disp_z, n_hvg - 1)[:n_hvg]
    return top_idx


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.6):
    """
    Weighted average of diffusion powers:

        (w0 * I + w1 * P + … + w_n * Pⁿ) / Σ w_i   @ data

    where w_i = weight_decay**i (geometric weighting, w0 = 1).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Data to be diffused (row‑stochastic already normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Geometric decay factor; larger values → more weight on high‑order
        powers, smaller → stronger emphasis on the raw data.

    Returns
    -------
    result : np.ndarray, shape (n_cells, n_features)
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


def _lowrank_approximation(X, n_components, random_state=None):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using randomized SVD.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    n_components : int
        Number of singular vectors to retain.
    random_state : int or RandomState, optional
        Seed for reproducibility.

    Returns
    -------
    X_lowrank : np.ndarray, shape (n_cells, n_genes)
        Re‑constructed matrix with negative entries set to 0 and rows again
        normalised to sum to 1.
    """
    if n_components is None or n_components <= 0:
        return X

    n_cells, n_genes = X.shape
    n_components = int(min(n_components, n_cells - 1, n_genes - 1))
    if n_components <= 0:
        return X

    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        n_iter=5,
        random_state=random_state,
    )
    transformed = svd.fit_transform(X)
    X_recon = svd.inverse_transform(transformed)

    # Clip negative entries (they have no biological meaning)
    np.maximum(X_recon, 0, out=X_recon)

    # Re‑normalise rows to make matrix stochastic again
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums

    return X_recon


def _shrink_small_values_conditional(X, beta, thresh=0.8):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping x → x²/(x+β) is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 0.8)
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
    beta_shrink=0.04,
    shrink_thresh=0.8,
    blend_alpha=0.85,
    cumulative=True,
    weight_decay=0.7,
    lowrank_components=None,
    verbose=False,
    offset=0.5,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC diffusion
    pipeline (reverse‑normalisation, dispersion‑based HVG selection, weighted
    cumulative diffusion, optional low‑rank reconstruction and conditional
    small‑value shrinkage).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn : int, optional
        Number of nearest neighbours for the graph.  If ``None`` defaults to
        ``max(10, int(0.015 * n_cells))``.
    t : int, optional
        Highest diffusion power to include.  ``None`` → ``5``.
    n_pca : int, optional
        Number of PCA dimensions for the graph.  ``None`` →
        ``min(80, n_hvg)``.
    decay : float, optional
        Gaussian kernel decay used by ``graphtools``; default ``0.4``.
    knn_max : int, optional
        Upper bound on neighbours examined during graph building.
        ``None`` → ``knn * 5``.
    random_state : int or None, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(4000, int(0.25 * n_genes))``.
    beta_shrink : float, default 0.04
        Strength of the conditional small‑value shrinkage.
    shrink_thresh : float, default 0.8
        Upper bound for values considered “small” in the shrinkage step.
    blend_alpha : float, default 0.85
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).  ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        If ``True`` use the weighted‑cumulative diffusion; otherwise a
        single‑power diffusion of exactly ``t`` steps.
    weight_decay : float, default 0.7
        Geometric decay factor for the weighted cumulative diffusion.
    lowrank_components : int or None, optional
        Number of singular vectors kept in the low‑rank post‑processing step.
        ``None`` → ``n_pca``.
    verbose : bool, default False
        If set, prints progress information.
    offset : float, default 0.5
        Offset added before the √‑transform (stability for zeros).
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

    # ---- hyper‑parameter defaults tuned for PBMC --------------------
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 5  # a touch stronger smoothing than the reference
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)
    if lowrank_components is None:
        lowrank_components = n_pca

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t,
              "n_pca:", n_pca,
              "decay:", decay,
              "n_hvg:", n_hvg,
              "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay,
              "cumulative:", cumulative,
              "lowrank_components:", lowrank_components)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (with offset for zeros)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    # Row‑stochastic matrix: each row sums to 1.0
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3️⃣  Dispersion‑based HVG selection (used only for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size,
              "genes used for graph")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (graphtools)
    # ------------------------------------------------------------------
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # graphtools can be noisy on warnings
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
    # 5️⃣  Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            # classic single‑step diffusion (no weighting)
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank reconstruction (optional but often beneficial)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank projection (k = {})".format(
                lowrank_components))
        data = _lowrank_approximation(data, lowrank_components,
                                      random_state=rnd)

    # ------------------------------------------------------------------
    # 7️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform **and** restore original (sqrt) library size
    # ------------------------------------------------------------------
    # Multiply by the saved sqrt‑library size BEFORE squaring
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )
    # Inverse √‑transform
    data = np.square(data) - offset
    # Numerical safety – enforce non‑negativity
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage (β={}, "
                  "thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink,
                                                shrink_thresh)

    # ------------------------------------------------------------------
    # 🔟  Final safety net – enforce non‑negativity again
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
