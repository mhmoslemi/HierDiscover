# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC benchmark, version 2)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
import warnings


# ----------------------------------------------------------------------
#  Helper functions
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on
    mean‑dispersion (variance‑stabilised space).

    Parameters
    ----------
    X_norm : np.ndarray (n_cells, n_genes)
        Row‑normalised (library‑size normalised) data – typically the
        √‑stabilised matrix.
    n_hvg : int
        Number of genes to keep.  If ``None`` or outside a sensible range,
        all genes are returned.
    n_bins : int, optional (default = 20)
        Number of bins used for mean‑dispersion normalisation.

    Returns
    -------
    hvgs : np.ndarray of int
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


def _diffuse_weighted_average(data, diff_op, t):
    """
    Diffuse ``data`` with the diffusion operator ``diff_op`` for ``t`` steps
    and return a *weighted* average of the intermediate states.
    The weight of step ``i`` is ``i`` (linear increase), which gives more
    emphasis to later, smoother states without extra multiplications.

    Parameters
    ----------
    data : np.ndarray (n_cells, n_genes)
        Normalised data to diffuse.
    diff_op : scipy.sparse.csr_matrix (n_cells, n_cells)
        Row‑stochastic transition matrix.
    t : int
        Number of diffusion steps (≥ 1).

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    if t <= 0:
        return data

    cur = data.copy()
    acc = np.zeros_like(data)
    total_weight = 0.0

    for i in range(1, t + 1):
        cur = diff_op.dot(cur)          # one diffusion step
        w = float(i)                    # linear weight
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
    blend_alpha=0.78,
    scale_columns=True,
    column_scale_clip=3.0,
    low_gene_counts=3,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC diffusion
    pipeline.

    The function follows the “reversed‑normalisation” order that gives the
    best Poisson‑loss (normalise in √‑space, denoise, then invert) and
    adds a few proven tricks that improve the log‑normalised MSE:

    * weighted multi‑step diffusion (linear weighting of steps);
    * a slightly denser k‑NN graph (≈ 2 % of cells);
    * optional gene‑wise column scaling (clipped);
    * conditional shrinkage of tiny values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).  Must be non‑negative.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see original
        implementation – control the graph construction and diffusion.
    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.
    hvg_method : {"disp", "var"}
        Strategy for HVG selection. ``"disp"`` (default) uses mean‑dispersion;
        ``"var"`` falls back to pure variance ranking.
    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).
    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix (``α·diffused + (1‑α)·raw``).
    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total.
        The scaling factor is clipped by ``column_scale_clip``.
    column_scale_clip : float, default 3.0
        Maximum absolute multiplicative factor applied during column scaling.
    low_gene_counts : int, default 3
        Genes with a total raw count ≤ ``low_gene_counts`` are ignored for
        HVG selection (they are usually noise).
    verbose : bool, default False
        Print progress messages.
    kwargs : dict
        Additional keyword arguments are ignored (kept for API compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & hyper‑parameter defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to a dense ndarray (float64) – scprep works with both dense &
    # sparse inputs, but downstream diffusion needs a dense matrix for the
    # multiplication with the sparse transition operator.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # Default hyper‑parameters (chosen for PBMC‑type data)
    if knn is None:
        # 2 % of cells, but at least 5 neighbours
        knn = max(5, int(0.02 * n_cells))
    if t is None:
        t = 3
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        # a richer PCA space (up to 100 components) often yields a
        # more faithful neighbour graph while staying fast.
        n_pca = min(100, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "hvg_method:", hvg_method)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like constant 0.5)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # X_norm now has row‑sums equal to 1 (L1‑normalised in √‑space)

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection – only the reduced gene set is used for the graph.
    #     Very low‑count genes are discarded before the HVG step.
    # ------------------------------------------------------------------
    if low_gene_counts > 0:
        gene_counts = X_arr.sum(axis=0)
        keep_mask = gene_counts > low_gene_counts
    else:
        keep_mask = np.ones(n_genes, dtype=bool)

    # Apply HVG selection only on the genes that passed the low‑count filter
    if hvg_method == "disp":
        candidate_genes = np.where(keep_mask)[0]
        if candidate_genes.size == 0:
            warnings.warn("All genes were filtered out by low_gene_counts – "
                          "fallback to using all genes.")
            candidate_genes = np.arange(n_genes)
        # Sub‑matrix for HVG selection
        X_candidate = X_norm[:, candidate_genes]
        hvgs_sel = _select_hvg_dispersion(X_candidate, n_hvg)
        hvgs = candidate_genes[hvgs_sel]
    else:  # variance‑based fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.where(keep_mask)[0]
        else:
            variances = np.var(X_norm[:, keep_mask], axis=0)
            hvgs_idx = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
            hvgs = np.where(keep_mask)[0][hvgs_idx]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools does a fast PCA internally)
    # ------------------------------------------------------------------
    X_graph = X_norm[:, hvgs]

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
    diff_op = graph.diff_op  # row‑stochastic transition matrix (CSR)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data using a weighted‑average
    #     of the first ``t`` diffusion steps.
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_weighted_average(X_norm, diff_op, t)
    else:
        data = X_norm

    # ------------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix (helps avoid over‑smoothing)
    # ------------------------------------------------------------------
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if blend_alpha < 1.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approx counts
    data = data * libsize_sqrt[:, np.newaxis]  # multiply back by sqrt library size

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)               # raw totals per gene
        den_gene_sum = data.sum(axis=0)                # totals after diffusion
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # clip to avoid exploding low‑expressed genes
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        data = data * scale_factors[np.newaxis, :]     # broadcast over rows

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return a dense np.ndarray with the same shape as the input
    # ------------------------------------------------------------------
    return data
