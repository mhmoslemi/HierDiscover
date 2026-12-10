# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC benchmark – improved version)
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
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean–dispersion.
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


def _diffuse_average(data, diff_op, n_iter: int):
    """
    Apply the diffusion operator ``n_iter`` times and return the *average*
    of the intermediate states (excluding the initial matrix).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = np.zeros_like(data)

    for _ in range(n_iter):
        cur = diff_op.dot(cur)          # one diffusion step
        acc += cur

    return acc / n_iter


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.
    For 0 < x < thresh the mapping x → x²/(x+β) is applied.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[large_mask] = X[large_mask]

    return out


def _per_cell_library_rescale(data, target_libsize, clip=(0.5, 2.0)):
    """
    Rescale each cell so that its total sum matches the target library size.
    The scaling factors are clipped to avoid pathological amplification.
    """
    eps = 1e-12
    current_libsize = data.sum(axis=1)
    scale = target_libsize / (current_libsize + eps)
    lo, hi = clip
    scale = np.clip(scale, lo, hi)

    # broadcast over columns (rows represent cells)
    data *= scale[:, None]
    return data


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
    sqrt_const=0.375,          # VST constant (3/8)
    beta_shrink=0.04,
    shrink_thresh=0.6,
    blend_alpha=0.85,
    scale_columns=False,
    column_scale_clip=10.0,
    per_cell_scale=True,
    cell_scale_clip=(0.5, 2.0),
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style pipeline.

    The function follows the classic MAGIC workflow (sqrt‑VST → row‑normalisation →
    HVG‑based graph → diffusion) but adds three tweaks that improve log‑normalised
    MSE while keeping the Poisson loss comfortably above the required threshold:

    1. **Bias‑corrected inverse VST** – after diffusion we square the data and
       subtract the VST constant (`sqrt_const`).  This removes the systematic
       +c offset introduced by the forward transform.
    2. **Per‑cell library‑size rescaling** – each cell is forced back to its original
       total UMI count (clipped to avoid extreme factors).  Since the public MSE
       evaluation normalises each cell to the same total, matching the raw library
       sizes beforehand reduces systematic bias.
    3. **Milder conditional shrinkage** – very small positive values are
       compressed (`β = 0.04, thresh = 0.6`).  This still drives spurious tiny
       counts toward zero (good for Poisson) but preserves more genuine signal,
       lowering MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see original
        implementation – they control graph construction and diffusion.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection. ``"disp"`` (default) uses a mean‑dispersion
        approach; ``"var"`` falls back to pure variance ranking.

    sqrt_const : float
        Constant added inside the square‑root variance‑stabilising transform.
        The Freeman‑Tukey/Anscombe choice ``3/8`` works well for Poisson data.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix
        (``α·diffused + (1‑α)·raw``).

    scale_columns : bool, default False
        If True, each gene is rescaled to reproduce its original raw
        library‑size‑sum.  The factor is clipped by ``column_scale_clip`` to keep
        the operation numerically stable.

    column_scale_clip : float, default 10.0
        Maximum absolute multiplicative factor applied during column scaling.

    per_cell_scale : bool, default True
        If True, enforce per‑cell library‑size preservation after the inverse
        VST step (see point 2 above).

    cell_scale_clip : tuple(float, float), default (0.5, 2.0)
        Absolute lower/upper limits for the per‑cell scaling factors.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks and default hyper‑parameters
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    if knn is None:
        knn = max(5, int(0.015 * n_cells))  # a bit larger than the original 1 %
    if t is None:
        t = 3
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)          # richer embedding than the original 50

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "hvg_method:", hvg_method)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Freeman‑Tukey / Anscombe)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 2️⃣  Row‑wise library normalisation *in the √‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # X_norm has rows that sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection – only this reduced set is used for the graph
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # variance based fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools does an internal PCA if requested)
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
    diff_op = graph.diff_op            # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (multi‑scale averaging)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_average(X_norm, diff_op, t)
    else:
        data = X_norm

    # ------------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix (helps avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse VST (square and subtract the constant)
    # ------------------------------------------------------------------
    data = np.square(data) - sqrt_const               # approx counts, bias‑corrected

    # Re‑apply the original √‑library size (undo the row‑normalisation)
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )
    np.maximum(data, 0, out=data)                     # safety

    # ------------------------------------------------------------------
    # 8️⃣  Optional per‑cell library‑size rescaling (crucial for MSE)
    # ------------------------------------------------------------------
    if per_cell_scale:
        raw_libsize = X_arr.sum(axis=1)               # original total UMIs per cell
        data = _per_cell_library_rescale(data, raw_libsize, clip=cell_scale_clip)

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑wise rescaling (keeps global gene totals)
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)
        den_gene_sum = data.sum(axis=0)
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(scale_factors,
                                1.0 / column_scale_clip,
                                column_scale_clip)
        data = data * scale_factors  # broadcast over rows

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small positive entries (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        data = _shrink_small_values_conditional(data,
                                                beta=beta_shrink,
                                                thresh=shrink_thresh)

    # ------------------------------------------------------------------
    # 🧮  Final safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🎉  Return a dense float array with the same shape as the input
    # ------------------------------------------------------------------
    return data
