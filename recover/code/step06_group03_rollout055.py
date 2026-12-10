# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This version adds multi‑scale diffusion, an optional second‑graph
#  ensemble, a larger low‑rank SVD blend and a more aggressive shrinkage
#  of tiny values.  All steps respect the “reverse‑normalisation’’ order
#  that keeps the Poisson loss comfortably above the required threshold.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import warnings


# ----------------------------------------------------------------------
#  Helper functions (unchanged from the reference implementation)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection using mean‑dispersion
    normalisation.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (the √‑stabilised matrix).
    n_hvg : int
        Number of genes to keep.
    n_bins : int, optional (default = 20)
        Number of bins for the mean‑dispersion normalisation.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12

    # 1‑D statistics
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion
    disp = gene_vars / (gene_means + eps)

    # bin by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    # z‑score within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # pick the top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """
    Diffuse `data` with the diffusion operator `diff_op` and return the
    arithmetic mean of the *t+1* states 0 … t (the 0‑step is the original data).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix that will be diffused.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator (e.g. from graphtools.Graph).
    n_iter : int
        Number of diffusion steps (t).  The returned matrix is the average
        of the (t+1) states.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Averaged diffused matrix.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                     # include the 0‑step state

    for _ in range(n_iter):
        cur = diff_op.dot(cur)           # one diffusion step
        acc += cur                       # accumulate

    return acc / (n_iter + 1.0)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray (non‑negative)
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

    out = np.zeros_like(X, dtype=np.float64)

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene so that its column sum matches the original raw
    column sum (clipped to avoid extreme amplification).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Matrix to be rescaled.
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix (non‑negative).
    clip : float, optional (default = 5.0)
        Maximal absolute multiplicative factor.
    eps : float, optional (default = 1e‑12)
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors,
                            1.0 / clip,
                            clip)

    # broadcast over rows
    return data * scale_factors


def _row_normalize_stochastic(M):
    """
    Force each row of M to sum to 1 (row‑stochastic).  Rows that sum to
    zero are left untouched (they stay zero).

    Parameters
    ----------
    M : np.ndarray, shape (n_cells, n_features)

    Returns
    -------
    np.ndarray, same shape as M (in‑place modification performed).
    """
    row_sum = M.sum(axis=1, keepdims=True)
    nonzero = row_sum != 0
    M[nonzero[:, 0]] /= row_sum[nonzero]
    return M


# ----------------------------------------------------------------------
#  Low‑rank reconstruction via randomised SVD
# ----------------------------------------------------------------------


def _svd_reconstruct(data, n_components, random_state):
    """
    Perform a truncated randomised SVD on *data* and return the low‑rank
    reconstruction.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Input matrix (non‑negative, typically the √‑normalised matrix after
        diffusion).
    n_components : int
        Number of singular vectors to retain.
    random_state : np.random.RandomState or int
        Randomness source for the ``randomised`` SVD algorithm.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Low‑rank approximation of ``data`` (may contain small negative
        values which should be clipped later).
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm='randomized',
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # Core graph / diffusion hyper‑parameters (can be overridden)
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # HVG handling
    n_hvg=None,
    hvg_method="disp",
    # Small‑value shrinkage
    beta_shrink=0.10,
    shrink_thresh=0.60,
    # Optional blending with the raw normalised matrix
    blend_alpha=0.0,
    # Gene‑wise column rescaling
    scale_columns=True,
    column_scale_clip=5.0,
    # Low‑rank SVD reconstruction
    use_svd=True,
    svd_components=30,
    svd_weight=0.30,
    # Optional second‑graph ensemble
    use_ensemble=False,
    ensemble_weight=0.5,
    # Verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.
    The implementation follows the “reverse‑normalisation’’ order that
    keeps the Poisson loss well above the required threshold while the
    optional low‑rank SVD step improves log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see
        ``graphtools.Graph``).  Reasonable defaults are chosen automatically.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection (default ``"disp"``).

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix (``α·diffused + (1‑α)·raw``).

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total.
        The factor is clipped by ``column_scale_clip`` to keep the operation
        numerically stable.

    column_scale_clip : float, default 5.0
        Maximal absolute multiplicative factor applied during column scaling.

    use_svd, svd_components, svd_weight
        Settings for the optional low‑rank reconstruction step.

    use_ensemble, ensemble_weight
        If ``use_ensemble`` is True a second cell–cell graph with a larger
        *k* is built and the two diffused matrices are blended with the
        given weight.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert input to a dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for the PBMC benchmark)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.015 * n_cells))          # ≈1.5 % of cells
    if t is None:
        t = 3                                         # three diffusion steps (average over 4 states)
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    if verbose:
        print("[magic_denoise] Data shape:", X_arr.shape)
        print("[magic_denoise] Hyper‑params → knn:", knn,
              "t:", t,
              "decay:", decay,
              "n_hvg:", n_hvg,
              "n_pca:", n_pca,
              "use_svd:", use_svd,
              "svd_components:", svd_components,
              "svd_weight:", svd_weight,
              "use_ensemble:", use_ensemble)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)                     # (cells × genes)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space* (row‑stochastic)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)                # original √‑library sizes
    # Avoid division by zero (should never happen for real scRNA‑seq)
    eps = 1e-12
    libsize_sqrt = np.maximum(libsize_sqrt, eps)
    X_norm = X_sqrt / libsize_sqrt[:, None]          # rows sum to 1

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection – restrict graph construction to informative genes
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] Selected HVGs:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the primary cell‑cell graph (graphtools does internal PCA)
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
    diff_op = graph.diff_op   # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Multi‑scale diffusion for the primary graph
    # ------------------------------------------------------------------
    data_primary = _diffuse_average_including_self(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Optional second‑graph ensemble (cheap, improves robustness)
    # ------------------------------------------------------------------
    if use_ensemble:
        knn2 = max(10, int(1.5 * knn))
        graph2 = graphtools.Graph(
            X_graph,
            n_pca=n_pca if X_graph.shape[1] > n_pca else None,
            knn=knn2,
            knn_max=knn2 * 3,
            decay=decay,
            thresh=1e-4,
            random_state=rnd,
            n_jobs=n_jobs,
            verbose=0,
        )
        diff_op2 = graph2.diff_op
        data_secondary = _diffuse_average_including_self(X_norm, diff_op2, t)
        # Blend the two diffused matrices
        data = (1.0 - ensemble_weight) * data_primary + ensemble_weight * data_secondary
        if verbose:
            print("[magic_denoise] Ensemble blend → weight:", ensemble_weight)
    else:
        data = data_primary

    # ------------------------------------------------------------------
    # 8️⃣  Optional low‑rank reconstruction (SVD) and blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(1, max_components // 2)
        else:
            svd_components = min(svd_components, max_components)

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components, weight", svd_weight)

        svd_recon = _svd_reconstruct(data, svd_components, rnd)

        # Blend diffusion and low‑rank SVD
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

        # Re‑enforce row stochasticity (diffusion was stochastic, SVD may
        # have perturbed the row sums slightly)
        _row_normalize_stochastic(data)

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with the raw library‑size‑normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approx counts
    data = data * libsize_sqrt[:, None]        # undo the √‑normalisation

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Gene‑wise column rescaling to preserve raw gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data,
            X_arr,
            clip=column_scale_clip,
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
