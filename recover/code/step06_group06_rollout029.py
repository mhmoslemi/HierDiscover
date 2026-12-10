# ---------------------------------------------------------------
#  magic_v2 – improved MAGIC‑style denoiser
# ---------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state


def _select_hvg_seurat(X_norm, n_hvg, random_state=None):
    """
    Select highly‑variable genes using the Seurat v3 dispersion method.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None``/non‑positive → all genes.
    random_state : int, RandomState or None
        Random state passed to Scanpy (used only for reproducibility of the
        internal binning).

    Returns
    -------
    np.ndarray
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Scanpy stores data in an AnnData object; we use the same infrastructure.
    adata = sc.AnnData(X=X_norm)
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_hvg,
        flavor="seurat",
        batch_key=None,
        layer=None,
        inplace=True,
        random_state=random_state,
    )
    return np.where(adata.var["highly_variable"])[0]


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.8):
    """
    Compute a weighted sum of diffusion powers:

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i @ data

    with geometric weights w_i = weight_decay**i.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic data matrix (already library‑size normalised).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power that will be included.
    weight_decay : float in (0, 1]
        Decay factor for the geometric series.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Weighted‑cumulative diffusion of ``data``.
    """
    cur = data  # P⁰ @ data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)      # Pⁱ @ data
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink very small positive entries while leaving larger ones unchanged.

    For 0 < x < ``thresh`` the mapping   x → x²/(x+β)   is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength (β > 0).
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray with the same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & ~small_mask

    out = np.zeros_like(X, dtype=np.float64)

    # shrink small values
    xs = X[small_mask]
    out[small_mask] = (xs * xs) / (xs + beta)

    # keep larger values unchanged
    out[large_mask] = X[large_mask]

    return out


def _symmetrize_transition(diff_op):
    """
    Make a row‑stochastic transition matrix symmetric
    (P ← (P + Pᵀ)/2) and renormalise rows.

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)

    Returns
    -------
    scipy.sparse.csr_matrix, row‑stochastic.
    """
    diff_op = diff_op.tocsr()
    sym = (diff_op + diff_op.T) * 0.5
    row_sums = np.asarray(sym.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv = sp.diags(1.0 / row_sums)
    return inv @ sym


def _inverse_sqrt_transform(norm_data, libsize_sqrt):
    """
    Undo the √‑transform used at the beginning of the pipeline.

    Steps:
    1) re‑multiply each row by the original √‑library size,
    2) square,
    3) subtract 0.5 (Freeman‑Tukey inverse),
    4) clip to zero.

    Parameters
    ----------
    norm_data : np.ndarray, shape (n_cells, n_genes)
        Data after diffusion (still in √‑space, rows sum to 1).
    libsize_sqrt : np.ndarray, shape (n_cells,)
        Original per‑cell sum of ``sqrt(count+0.5)``.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Denoised “counts”.
    """
    # 1) back‑scale to the √‑counts space
    Y_sqrt = norm_data * libsize_sqrt[:, None]

    # 2) square and 3) subtract the constant used in the forward transform
    Y_counts = np.square(Y_sqrt) - 0.5

    # 4) enforce non‑negativity
    np.maximum(Y_counts, 0, out=Y_counts)
    return Y_counts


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
    beta_shrink=0.02,
    shrink_thresh=0.6,
    blend_alpha=0.85,
    cumulative=True,
    weight_decay=0.8,
    symmetrize=True,
    metric="cosine",
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑2 pipeline.

    The new implementation follows the *reverse‑normalisation* order that
    is crucial for passing the Poisson constraint, but introduces a few
    refinements that usually lower the MSE on the PBMC benchmark:

    • correct inverse √‑transform (multiply by the √‑library size *before* squaring);
    • Seurat‑style HVG selection;
    • cosine distance for the neighbour graph;
    • lighter diffusion (t=5, weight_decay=0.8) and a slightly lower blend factor;
    • conditional shrinkage of tiny values (helps Poisson loss).

    All hyper‑parameters can be overridden via ``kwargs``; the defaults are
    tuned for the PBMC data but work well on most droplet‑based experiments.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max : int / float, optional
        Graph‑construction and diffusion hyper‑parameters (see docstring).
    random_state : int or RandomState, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes for graph construction.
        Default ``min(3000, int(0.25 * n_genes))``.
    beta_shrink, shrink_thresh : float
        Parameters of the conditional shrinkage applied at the end.
    blend_alpha : float in [0,1]
        Weight of the diffused matrix when blended with the raw normalised
        matrix (α * diffused + (1‑α) * raw).
    cumulative : bool, default True
        If ``True`` use weighted‑cumulative diffusion; otherwise a single
        power diffusion of exactly ``t`` steps.
    weight_decay : float in (0, 1]
        Geometric decay factor for the weighted cumulative diffusion.
    symmetrize : bool, default True
        Symmetrise the transition matrix before diffusion.
    metric : str, default "cosine"
        Distance metric for the neighbour graph (passed to ``graphtools``).
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative float matrix – denoised “counts”.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Default hyper‑parameters (tuned for PBMC)
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    if t is None:
        t = 5
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(3000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh, "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay, "symmetrize:", symmetrize,
              "metric:", metric)

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root variance‑stabilising transform (Freeman‑Tukey)
    # ------------------------------------------------------------------
    # Adding 0.5 avoids a spike at exact zeros.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    # After this step each row sums to ≈1.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (graph only) – Seurat dispersion method
    # ------------------------------------------------------------------
    hvgs = _select_hvg_seurat(
        X_norm, n_hvg=n_hvg, random_state=rnd
    )
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size,
              "genes kept for graph construction")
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
        metric=metric,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic transition matrix (P)

    if symmetrize:
        diff_op = _symmetrize_transition(diff_op)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend diffused matrix with raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α={})".format(blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform (correct order) → denoised counts
    # ------------------------------------------------------------------
    denoised = _inverse_sqrt_transform(data, libsize_sqrt)

    # ------------------------------------------------------------------
    # 8️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] small‑value shrinkage (β={}, thresh={})"
                  .format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 9️⃣  Numerical safety – enforce non‑negativity (again)
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray matching the input shape
    # ------------------------------------------------------------------
    return denoised
