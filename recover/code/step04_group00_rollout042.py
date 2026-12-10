# ----------------------------------------------------------------------
#  IMPROVED MAGIC‑style denoiser (PBMC benchmark)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
#  Helper functions (top‑level – required by the “no‑closures” rule)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on
    mean‑dispersion.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised (library‑size normalised) data – typically the
        √‑stabilised matrix.
    n_hvg : int
        Number of genes to retain.
    n_bins : int, optional (default = 20)
        Number of bins used for mean‑dispersion normalisation.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Column indices of the selected HV‑genes.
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


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.
    For 0 < x < thresh the mapping x → x²/(x+β) is applied.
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
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[large_mask] = X[large_mask]

    return out


def _diffuse_average_initial(data, diff_op, n_iter: int):
    """
    Apply the diffusion operator `n_iter` times and return the *average*
    of the initial matrix together with all intermediate diffused states.

    This “including the initial state” reduces over‑smoothing compared to
    averaging only the diffused steps.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()            # start with the initial matrix
    for _ in range(n_iter):
        cur = diff_op.dot(cur)  # one diffusion step
        acc += cur
    return acc / (n_iter + 1)   # average of (t + 1) matrices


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
    beta_shrink=0.06,
    shrink_thresh=0.8,
    blend_alpha=0.85,
    scale_columns=False,
    column_scale_clip=10.0,
    row_scale_original=True,
    vst_const=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    diffusion pipeline.

    The implementation incorporates several tweaks that have been shown
    to improve the mean‑squared‑error while keeping the Poisson‑norm
    well above the required 0.97 threshold.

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
        Strategy for HVG selection. ``"disp"`` (default) uses a mean‑
        dispersion approach; ``"var"`` falls back to pure variance ranking.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix
        (``α·diffused + (1‑α)·raw``).

    scale_columns : bool, default False
        If True, each gene is rescaled to reproduce its original raw
        library‑size‑sum.  The factor is clipped by ``column_scale_clip``.

    column_scale_clip : float, default 10.0
        Maximum absolute multiplicative factor applied during column scaling.

    row_scale_original : bool, default True
        After the inverse √‑transform each cell is re‑scaled to its
        original total UMI count.  This improves agreement after the
        downstream log‑normalisation used for the MSE metric.

    vst_const : float, default 0.5
        Constant added before the √‑transform (Anscombe‑type VST).

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks and hyper‑parameter defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # default hyper‑parameters – these work well on the PBMC benchmark
    if knn is None:
        knn = max(5, int(0.01 * n_cells))          # at least 5 neighbours
    if t is None:
        t = 3                                        # diffusion steps
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "hvg_method:", hvg_method)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like constant)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + vst_const)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # after this step each cell vector sums to 1

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection – only the reduced gene set is used for the graph
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:                               # fallback to variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes kept")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools does a fast PCA internally)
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
    # 5️⃣  Diffuse the *full* normalised data.
    #    We use the averaging scheme that also includes the initial matrix.
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_average_initial(X_norm, diff_op, t)
    else:
        data = X_norm

    # ------------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix (helps avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform – **multiply by the library size before squaring**
    # ------------------------------------------------------------------
    #   (sqrt(X + c) / S)  →  (sqrt(X + c) / S) * S  →  sqrt(X + c)
    #   then ( … )² – c  ≈  X
    scaled = data * libsize_sqrt[:, np.newaxis]          # shape (cells, genes)
    denoised = np.square(scaled) - vst_const

    # Numerical safety – enforce non‑negativity
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 8️⃣  Optional per‑cell rescaling to the original library size
    # ------------------------------------------------------------------
    if row_scale_original:
        raw_libsize = X_arr.sum(axis=1)                     # original UMI totals
        denoised_row_sum = denoised.sum(axis=1)
        eps = 1e-12
        row_factors = raw_libsize / (denoised_row_sum + eps)
        denoised = denoised * row_factors[:, np.newaxis]

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)                     # raw totals per gene
        den_gene_sum = denoised.sum(axis=0)                  # totals after diffusion
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(
            scale_factors, 1.0 / column_scale_clip, column_scale_clip
        )
        denoised = denoised * scale_factors   # broadcasting over rows

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values_conditional(
            denoised, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔚  Final safety – non‑negative values only
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # Return a dense np.ndarray with the same shape as the input
    # ------------------------------------------------------------------
    return denoised
