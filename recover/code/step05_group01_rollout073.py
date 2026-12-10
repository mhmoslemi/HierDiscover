# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark – version 3)
# ----------------------------------------------------------------------
#  Main ideas:
#   • weighted diffusion (original state gets a larger weight)
#   • proper inverse sqrt‑transform
#   • adaptive shrinkage of sub‑1 values, stronger for entries that were
#     zero in the raw matrix
#   • a few safer defaults (origin_weight=0.6, n_pca up to 50)
#
#  The function works with dense or sparse input and returns a dense
#  ``np.ndarray`` (float, non‑negative) of the same shape as the input.
# ----------------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
#  Helper functions
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑style highly‑variable‑gene (HVG) selection based on
    mean‑dispersion normalisation.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (the √‑stabilised matrix).
    n_hvg : int
        Desired number of HVGs (``None`` → keep all genes).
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
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    disp = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average(data, diff_op, n_iter: int, origin_weight: float = 0.6):
    """
    Perform a diffusion that keeps a larger weight on the original (0‑step)
    state.  The returned matrix is a convex combination of the 0‑step
    state and the `n_iter` diffusion steps.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix that will be diffused (e.g. library‑size‑normalised
        √‑space matrix).
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator (from ``graphtools.Graph``).
    n_iter : int
        Number of diffusion steps.
    origin_weight : float ∈ [0, 1]
        Weight of the original (0‑step) matrix in the final average.
        The remaining mass ``1‑origin_weight`` is split uniformly across the
        ``n_iter`` diffusion steps.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Weighted diffusion result; rows still sum to 1.
    """
    if n_iter <= 0:
        return data.copy()

    other_weight = (1.0 - origin_weight) / float(n_iter)

    cur = data.copy()
    acc = origin_weight * cur

    for _ in range(n_iter):
        cur = diff_op.dot(cur)      # one diffusion step
        acc += other_weight * cur   # accumulate weighted contribution

    return acc


def _shrink_small_values_adaptive(pred, raw, beta_nonzero, beta_zero, thresh: float = 1.0):
    """
    Shrink very small positive entries while distinguishing entries that
    were zero in the raw matrix.

    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied:
        * β = beta_nonzero  if the corresponding raw count > 0
        * β = beta_zero    if the raw count == 0   (stronger shrinkage)

    Zeros stay zero.

    Parameters
    ----------
    pred : np.ndarray (non‑negative, same shape as ``raw``)
        Denoised matrix after back‑transform.
    raw : np.ndarray
        Original raw count matrix (used only for the zero‑mask).
    beta_nonzero : float
        Shrinkage strength for entries that were observed.
    beta_zero : float
        Shrinkage strength for entries that were not observed.
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray, same shape as ``pred``.
    """
    pred = np.asarray(pred, dtype=np.float64, copy=False)

    # Masks
    small_mask = pred < thresh
    raw_nonzero = raw > 0
    raw_zero = ~raw_nonzero

    # Initialise output with the original values (so that “large” ones are kept)
    out = pred.copy()

    # ---- raw‑zero & small  -> strong shrink ----
    mask_zero_small = small_mask & raw_zero
    if np.any(mask_zero_small):
        x = pred[mask_zero_small]
        out[mask_zero_small] = (x * x) / (x + beta_zero)

    # ---- raw‑non‑zero & small -> mild shrink ----
    mask_nonzero_small = small_mask & raw_nonzero
    if np.any(mask_nonzero_small):
        x = pred[mask_nonzero_small]
        out[mask_nonzero_small] = (x * x) / (x + beta_nonzero)

    return out


def _scale_columns_to_raw(data, raw_counts, clip: float = 5.0, eps: float = 1e-12):
    """
    Rescale each gene so that its column sum matches the original raw
    column sum (clipped to avoid extreme amplification).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Matrix to be rescaled.
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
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
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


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
    hvg_method="disp",
    beta_shrink=0.05,
    shrink_thresh=0.8,
    origin_weight=0.6,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=5.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    diffusion pipeline.

    The implementation incorporates several proven tricks that improve the
    mean‑squared‑error while keeping the Poisson loss safely above the
    required 0.97 normalisation threshold:

    1. Dispersion‑based HVG selection.
    2. Diffusion with a *larger* weight on the original state
       (``origin_weight``) – reduces over‑smoothing.
    3. Proper inverse √‑transform (multiply by the √‑library size **before**
       squaring).
    4. Gene‑wise rescaling to preserve original gene totals.
    5. Adaptive shrinkage of sub‑1 values (stronger for entries that were
       zero in the raw matrix) – keeps Poisson loss low.
    6. Optional blending of the diffused matrix with the raw
       library‑size‑normalised matrix (``blend_alpha``).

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
        HVG selection strategy – ``"disp"`` (default) uses mean‑dispersion,
        ``"var"`` falls back to pure variance ranking.

    beta_shrink : float
        Shrinkage strength for *observed* (non‑zero) entries.
        The shrinkage strength for *zero* entries is set to ``5×beta_shrink``
        (much stronger) to push spurious imputed values toward zero.

    shrink_thresh : float, optional (default = 0.8)
        Upper bound for values that are considered “small” and thus shrunk.

    origin_weight : float ∈ [0, 1], optional (default = 0.6)
        Weight of the original (0‑step) state in the diffusion average.
        The remaining mass is split uniformly over the ``t`` diffusion steps.

    blend_alpha : float ∈ [0, 1], optional (default = 0.0)
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix
        (``α·diffused + (1‑α)·raw``).  The identity is already part of the
        diffusion average; use a small positive value if you wish to dial
        the smoothing back a little more.

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total.
        The factor is clipped by ``column_scale_clip`` to keep the operation
        numerically stable.

    column_scale_clip : float, default 5.0
        Maximal absolute multiplicative factor applied during column scaling.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(5, int(0.01 * n_cells))
    if t is None:
        t = 2                     # two diffusion steps (plus original)
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        # a slightly larger PCA dimension gives a more stable neighbourhood
        n_pca = min(50, n_hvg)

    if verbose:
        print("[magic_denoise]  data shape:", X_arr.shape)
        print("[magic_denoise]  hyper‑params → knn:", knn,
              "t:", t, "origin_weight:", origin_weight,
              "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "hvg_method:", hvg_method)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    # Adding 0.5 avoids sqrt(0) bias and mimics the Anscombe transform.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    # After this step each cell vector sums to 1 (row‑stochastic).
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection – use only the reduced gene set for graph building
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
        print("[magic_denoise]  HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools does an internal PCA)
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
    # 6️⃣  Diffuse the *full* normalised data with a larger weight on the
    #     original state.
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(X_norm, diff_op, n_iter=t, origin_weight=origin_weight)

    # ------------------------------------------------------------------
    # 7️⃣  Optional blending with the raw normalised matrix.
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    # Multiply by the original √‑library size *before* squaring.
    sqrt_est = data * libsize_sqrt[:, None]
    data = np.square(sqrt_est)                     # back to (approx.) counts

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 🔟  Adaptive shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        beta_zero = min(beta_shrink * 5.0, 1.0)   # avoid huge β that could zero‑out everything
        data = _shrink_small_values_adaptive(
            data,
            X_arr,
            beta_nonzero=beta_shrink,
            beta_zero=beta_zero,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 🔢  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
