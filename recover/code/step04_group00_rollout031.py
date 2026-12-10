# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark)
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
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion
    Z‑scores.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (typically the √‑stabilised matrix).
    n_hvg : int
        Number of genes to keep.
    n_bins : int, optional (default = 20)
        Number of bins for mean‑dispersion normalisation.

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
    bin_idx = np.digitize(log_means, bin_edges) - 1          # 0‑based

    # Z‑score within each bin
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


def _diffuse_weighted_average(data, diff_op, n_iter: int,
                              weight_scheme: str = "harmonic",
                              decay_weight: float = 0.5):
    """
    Diffuse ``data`` using ``diff_op`` and return a *weighted* average of the
    intermediate states (excluding the original matrix).  Three weighting
    schemes are supported:

    * ``linear``      – w_i = i   (more weight on later steps)
    * ``harmonic``    – w_i = 1 / i   (more weight on early steps)
    * ``exponential`` – w_i = decay_weight**(i‑1)

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Normalised data that will be diffused.
    diff_op : scipy.sparse matrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps to perform.
    weight_scheme : {"linear", "harmonic", "exponential"}, default "harmonic"
        Choice of weighting.
    decay_weight : float, default 0.5
        Decay factor for the exponential scheme.

    Returns
    -------
    avg : np.ndarray, shape (n_cells, n_genes)
        Weighted average of the diffused matrices.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = np.zeros_like(data, dtype=np.float64)
    total_weight = 0.0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)                # one diffusion step

        if weight_scheme == "linear":
            w = float(i)
        elif weight_scheme == "harmonic":
            w = 1.0 / float(i)
        elif weight_scheme == "exponential":
            w = decay_weight ** (i - 1)
        else:                                 # fallback to simple averaging
            w = 1.0

        acc += w * cur
        total_weight += w

    return acc / total_weight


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
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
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
    hvg_method="disp",
    beta_shrink=0.06,
    shrink_thresh=0.8,
    blend_alpha=0.9,
    scale_columns=True,
    column_scale_clip=10.0,
    weight_scheme="harmonic",
    decay_weight=0.5,
    transform_const=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The implementation incorporates a number of refinements that
    generally improve the log‑normalised MSE while preserving a very low
    Poisson loss (``poisson_norm`` ≥ 0.97).

    Highlights
    ----------
    * **Anscombe √‑transform** with proper inverse (subtract the constant after squaring).
    * **Cosine‑distance graph** for more biologically meaningful neighbour relations.
    * **Weighted multi‑step diffusion** (harmonic weighting by default) to keep more of the original signal.
    * **Optional gene‑wise rescaling** to restore original gene totals.
    * **Conditional shrinkage** of tiny values (helps the Poisson metric).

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
        Strategy for HVG selection. ``"disp"`` (default) uses the mean‑dispersion
        approach; ``"var"`` falls back to pure variance ranking.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix
        (``α·diffused + (1‑α)·raw``).

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total.
        The factor is clipped by ``column_scale_clip`` to keep the operation
        numerically stable.

    column_scale_clip : float, default 10.0
        Maximum absolute multiplicative factor applied during column scaling.

    weight_scheme : {"linear", "harmonic", "exponential"}
        How to weight the intermediate diffusion states.  The default
        ``"harmonic"`` puts more emphasis on early (less smoothed) steps.

    decay_weight : float, default 0.5
        Decay factor for the exponential weighting scheme.

    transform_const : float, default 0.5
        Constant added before the √‑transform (Anscombe‑type variance
        stabilisation).  The inverse transform subtracts the same constant.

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

    # dense view – required for the diffusion step (diff_op @ dense_matrix)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # sensible defaults that work well for PBMC‑scale data
    if knn is None:
        knn = max(5, int(np.sqrt(n_cells)))          # ~√N rule of thumb
    if t is None:
        t = 3                                         # number of diffusion steps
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
              "n_hvg:", n_hvg, "hvg_method:", hvg_method,
              "weight_scheme:", weight_scheme)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑type)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + transform_const)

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
    else:  # simple variance‑based fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (cosine distance works well for count data)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric="cosine",
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data using weighted averaging
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(X_norm, diff_op, t,
                                         weight_scheme=weight_scheme,
                                         decay_weight=decay_weight)
    else:
        data = X_norm

    # ------------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix (avoids over‑smoothing)
    # ------------------------------------------------------------------
    if not (0 <= blend_alpha <= 1):
        raise ValueError("blend_alpha must be within [0, 1]")
    if blend_alpha < 1.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Restore per‑cell library scaling (still in √‑space)
    # ------------------------------------------------------------------
    # libsize_sqrt has shape (n_cells,); broadcasting over columns
    data = data * libsize_sqrt[:, np.newaxis]

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform (subtract the same constant)
    # ------------------------------------------------------------------
    data = np.square(data) - transform_const
    np.maximum(data, 0, out=data)   # clip negative values introduced by subtraction

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)          # original library totals per gene
        den_gene_sum = data.sum(axis=0)           # totals after diffusion
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        scale_factors = np.clip(scale_factors,
                                1.0 / column_scale_clip,
                                column_scale_clip)
        data = data * scale_factors[np.newaxis, :]   # broadcast over rows

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        data = _shrink_small_values_conditional(data,
                                                beta=beta_shrink,
                                                thresh=shrink_thresh)

    # ------------------------------------------------------------------
    # 🔟🔟  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return a dense np.ndarray with the same shape as the input
    # ------------------------------------------------------------------
    return data
