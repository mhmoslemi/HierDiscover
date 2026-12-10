# ---------------------------------------------------------------
#  Improved MAGIC‑style denoiser with Anscombe transform
#  (no side‑effects, pure function, works on dense or sparse X)
# ---------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import graphtools
import scanpy as sc
import anndata
from sklearn.utils import check_random_state
from sklearn.metrics import pairwise_distances


# -----------------------------------------------------------------
# Helper functions (all top‑level, no closures)
# -----------------------------------------------------------------
def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the most variable genes.
    Simple variance based selection – fast and works on the
    normalised (sqrt/Anscombe) space.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.7):
    """
    Weighted‑cumulative diffusion:
        (∑_{i=0}^{n_iter} w_i P^i) / (∑ w_i)   with   w_i = weight_decay**i
    """
    cur = data                     # P⁰ @ data
    w = 1.0
    accum = cur * w
    total_weight = w

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)     # Pⁱ @ data
        w = weight_decay ** i
        accum += cur * w
        total_weight += w

    return accum / total_weight


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    For 0 < x < thresh replace  x → x²/(x+β) .
    Zeros are left untouched.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & ~small_mask

    out = np.zeros_like(X, dtype=np.float64)

    xs = X[small_mask]
    out[small_mask] = (xs * xs) / (xs + beta)

    out[large_mask] = X[large_mask]
    return out


def _symmetrize_transition(diff_op):
    """
    Make a row‑stochastic transition matrix symmetric:
        P ← (P + Pᵀ) / 2   and renormalise rows.
    """
    diff_op = diff_op.tocsr()
    sym = (diff_op + diff_op.T) * 0.5
    row_sums = np.asarray(sym.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv = sp.diags(1.0 / row_sums)
    return inv @ sym


def _doubly_stochastic(P, n_iter=5):
    """
    Sinkhorn–Knopp balancing to obtain a (approximately) doubly‑stochastic
    matrix.  Only a few iterations are needed for typical scRNA‑seq graphs.
    Returns a row‑stochastic matrix.
    """
    P = P.tocsr().astype(np.float64)

    # initialise scaling vectors
    r = np.ones(P.shape[0])
    c = np.ones(P.shape[1])

    for _ in range(n_iter):
        # row scaling
        row_sum = np.asarray(P.dot(c)).ravel()
        row_sum[row_sum == 0] = 1.0
        r = 1.0 / row_sum
        P = sp.diags(r) @ P

        # column scaling
        col_sum = np.asarray(P.T.dot(r)).ravel()
        col_sum[col_sum == 0] = 1.0
        c = 1.0 / col_sum
        P = P @ sp.diags(c)

    # final row‑normalisation (ensures stochastic rows)
    row_sum = np.asarray(P.sum(axis=1)).ravel()
    row_sum[row_sum == 0] = 1.0
    inv = sp.diags(1.0 / row_sum)
    return inv @ P


# -----------------------------------------------------------------
# Main denoiser
# -----------------------------------------------------------------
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
    blend_alpha=0.92,
    cumulative=True,
    weight_decay=0.7,
    symmetrize=True,
    doubly_stochastic=False,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved
    MAGIC‑style pipeline that respects the *reverse‑normalisation*
    order required for a good Poisson score.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max : graph‑construction hyper‑parameters.
    n_hvg : int or None (default: ~25 % of genes, capped at 4000)
        Number of highly‑variable genes used for graph construction.
    beta_shrink, shrink_thresh : parameters of the conditional shrinkage
        applied to very small positive values after back‑transformation.
    blend_alpha : float in [0,1]
        Weight of the diffused matrix when blended with the raw‑normalised
        matrix (α·diffused + (1‑α)·raw).  Reduces oversmoothing.
    cumulative, weight_decay : diffusion options.
    symmetrize : bool (default True) – symmetrise the transition matrix.
    doubly_stochastic : bool (default False) – apply Sinkhorn‑Knopp balancing.
    verbose : bool – print progress information.
    random_state : int or None – reproducibility seed.
    n_jobs : int – number of CPUs used by graphtools (≤ 2 in the
        competition).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative float matrix – denoised “counts”.
    """
    # -------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # -------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 6
    if decay is None:
        decay = 0.4
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay,
              "symmetrize:", symmetrize,
              "doubly_stochastic:", doubly_stochastic)

    # -------------------------------------------------------------
    # 1️⃣  Anscombe variance‑stabilising transform
    # -------------------------------------------------------------
    # 2·√(x + 3/8) is the exact VST for Poisson data.
    X_ans = 2.0 * np.sqrt(X_arr + 3.0 / 8.0)

    # -------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the Anscombe space*
    # -------------------------------------------------------------
    # After this step each row sums to ≈1 (row‑stochastic).
    X_norm, libsize_ans = scprep.normalize.library_size_normalize(
        X_ans, rescale=1.0, return_library_size=True
    )
    # libsize_ans is a 1‑d array with the original row‑sums of X_ans.

    # -------------------------------------------------------------
    # 3️⃣  HVG selection (graph only)
    # -------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes for graph")
    X_graph = X_norm[:, hvgs]

    # -------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (graphtools)
    # -------------------------------------------------------------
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix (P)

    # -------------------------------------------------------------
    # 5️⃣  Optional symmetrisation / doubly‑stochastic balancing
    # -------------------------------------------------------------
    if symmetrize:
        diff_op = _symmetrize_transition(diff_op)
    if doubly_stochastic:
        diff_op = _doubly_stochastic(diff_op, n_iter=5)

    # -------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data
    # -------------------------------------------------------------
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

    # -------------------------------------------------------------
    # 7️⃣  Blend with the raw normalised matrix (helps to keep
    #    high‑frequency signal)
    # -------------------------------------------------------------
    if 0.0 < blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending (α = {:.3f})".format(blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # -------------------------------------------------------------
    # 8️⃣  Inverse Anscombe transform & exact library‑size restoration
    # -------------------------------------------------------------
    # Multiply by original (Anscombe) library size L_i, undo the VST,
    # then rescale each cell back to its original total count.
    #   x̂ = ( (data * L_i) / 2 )² − 3/8
    #   scale to original libsize Σ_j x_ij
    # -----------------------------------------------------------------
    # 8a – undo the row‑normalisation (multiply by L_i)
    data = data * libsize_ans[:, None]          # shape (n_cells, n_genes)

    # 8b – invert the Anscombe transform
    data = (data / 2.0) ** 2 - 3.0 / 8.0

    # 8c – enforce non‑negativity before the final scaling
    np.maximum(data, 0, out=data)

    # 8d – restore the exact per‑cell library size
    original_libsize = X_arr.sum(axis=1)        # Σ_j x_ij  (raw counts)
    current_libsize = data.sum(axis=1)
    # avoid division by zero (cells that were all zeros stay zero)
    scale_factors = np.divide(
        original_libsize,
        current_libsize,
        out=np.ones_like(original_libsize),
        where=current_libsize != 0,
    )
    data = data * scale_factors[:, None]

    # -------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small values
    # -------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] small‑value shrinkage (β={}, thresh={})"
                  .format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(
            data, beta_shrink, shrink_thresh
        )

    # -------------------------------------------------------------
    # 🔟  Final safety – enforce non‑negativity and return dense array
    # -------------------------------------------------------------
    np.maximum(data, 0, out=data)
    return data
