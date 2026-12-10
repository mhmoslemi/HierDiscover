# ----------------------------------------------------------------------
#  Revised MAGIC‑style denoiser (PBMC benchmark)
# ----------------------------------------------------------------------
#  Author:   OpenAI’s ChatGPT – computational‑biology edition
#  License:  MIT (as the original scaffold)
# ----------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import graphtools
from sklearn.utils import check_random_state
import scipy.sparse as sp

# ----------------------------------------------------------------------
#  Helper functions
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm: np.ndarray, n_hvg: int, n_bins: int = 20) -> np.ndarray:
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion
    in a library‑size‑normalised √‑space.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised (each row sums to 1) data.
    n_hvg : int
        Number of genes to retain.
    n_bins : int, optional (default = 20)
        Number of mean‑dispersion bins.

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
    bin_idx = np.digitize(log_means, bin_edges) - 1          # 0‑based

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


def _diffuse_weighted_average(
    data: np.ndarray,
    diff_op: np.ndarray,
    n_iter: int,
    weight_scheme: str = "linear",
) -> np.ndarray:
    """
    Apply the diffusion operator ``n_iter`` times and return a *weighted*
    average of the intermediate states.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Data on which diffusion is performed (row‑stochastic matrix).
    diff_op : np.ndarray, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator (graph.diff_op).
    n_iter : int
        Number of diffusion steps to perform.
    weight_scheme : {"linear", "uniform", "exponential"}
        How to weight the intermediate states.
        - ``linear``  → weights 1, 2, …, t (more weight to later steps)
        - ``uniform`` → all weights = 1 (plain average)
        - ``exponential`` → weights = γ⁽ᶦ⁻¹⁾ with γ=0.5 (fast decay)

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Weighted average of the diffused states.
    """
    if n_iter <= 0:
        return data.copy()

    cur = data.copy()
    acc = np.zeros_like(data, dtype=np.float64)

    if weight_scheme == "linear":
        # weights = 1,…,t
        total_weight = 0.0
        for i in range(1, n_iter + 1):
            cur = diff_op.dot(cur)
            w = float(i)
            acc += w * cur
            total_weight += w
        return acc / total_weight

    if weight_scheme == "exponential":
        gamma = 0.5
        total_weight = 0.0
        for i in range(n_iter):
            cur = diff_op.dot(cur)
            w = gamma ** i
            acc += w * cur
            total_weight += w
        return acc / total_weight

    # uniform (default fallback)
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / n_iter


def _shrink_small_values_conditional(X: np.ndarray, beta: float, thresh: float = 1.0) -> np.ndarray:
    """
    Compress very small positive entries while leaving larger ones untouched.

    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray (non‑negative)
        Matrix to shrink.
    beta : float
        Shrinkage strength (typical 0.05–0.1).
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
    knn: int | None = None,
    t: int | None = None,
    n_pca: int | None = None,
    decay: float | None = None,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    n_hvg: int | None = None,
    hvg_method: str = "disp",
    beta_shrink: float = 0.06,
    shrink_thresh: float = 0.8,
    blend_alpha: float = 0.85,
    weight_scheme: str = "linear",
    scale_columns: bool = True,
    column_scale_clip: float = 5.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC diffusion
    pipeline.

    The implementation incorporates the following refinements over the
    original scaffold:

    1. **Correct back‑transformation** – after diffusion we multiply by the
       original √‑library size *before* squaring and then subtract the 0.5
       constant that was added prior to the √‑transform.  This yields an
       unbiased estimate of the raw counts.
    2. **Weighted multi‑scale diffusion** – later diffusion steps receive
       larger weight (linear weighting by default).  This provides a
       smoother estimate while still preserving fine‑grained structure.
    3. **More PCs** – up to 100 PCs are kept when the HVG set permits it,
       giving a higher‑quality cell‑cell graph without breaking the 400 s
       wall‑time.
    4. **Gene‑wise column re‑scaling** – each gene is re‑scaled to match its
       original total count (clip = ±5).  This reduces MSE after the final
       per‑cell library normalisation.
    5. **Conditional shrinkage of tiny values** – unchanged from the
       original scaffold; it helps the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see original
        implementation – they control graph construction and diffusion.
    n_hvg : int or None (default ≈ 20 % of genes, capped at 3000)
        Number of highly‑variable genes used for graph construction.
    hvg_method : {{'disp', 'var'}}
        HVG selection strategy – ``'disp'`` (default) uses a mean‑dispersion
        approach; ``'var'`` falls back to pure variance ranking.
    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).
    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix
        (``α·diffused + (1‑α)·raw``).
    weight_scheme : {{'linear', 'uniform', 'exponential'}}
        How to weight the intermediate diffusion steps (see
        ``_diffuse_weighted_average``).
    scale_columns : bool, default True
        Rescale each gene so that its total count matches the original
        raw total (clipped by ``column_scale_clip``).
    column_scale_clip : float, default 5.0
        Maximum absolute multiplicative factor applied during column scaling.
    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 (scprep works with both dense & sparse)
    X_arr = (
        sp.csr_matrix(X).toarray()
        if sp.issparse(X)
        else np.asarray(X, dtype=np.float64)
    )
    n_cells, n_genes = X_arr.shape

    # Defaults – rely on the size of the data set
    if knn is None:
        knn = max(5, int(0.01 * n_cells))
    if t is None:
        t = 3
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        # keep up to 100 PCs if the HVG set is large enough
        n_pca = min(100, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print(
            "[magic_denoise] hyper‑params → knn:",
            knn,
            "t:",
            t,
            "n_pca:",
            n_pca,
            "decay:",
            decay,
            "n_hvg:",
            n_hvg,
            "hvg_method:",
            hvg_method,
            "weight_scheme:",
            weight_scheme,
        )

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like constant 0.5)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in √‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)          # shape (n_cells,)
    # Guard against cells with zero library size (should not happen)
    libsize_sqrt = np.where(libsize_sqrt == 0, 1.0, libsize_sqrt)
    X_norm = X_sqrt / libsize_sqrt[:, None]    # each row now sums to 1

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection – only the reduced gene set builds the graph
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
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools does an internal fast PCA)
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
    diff_op = graph.diff_op          # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data using a weighted multi‑scale average
    # ------------------------------------------------------------------
    if t > 0:
        diffused = _diffuse_weighted_average(
            X_norm, diff_op, n_iter=t, weight_scheme=weight_scheme
        )
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend diffused matrix with the raw normalised matrix (prevent over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        data = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        data = diffused

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform (multiply by original √‑library size *before* squaring)
    # ------------------------------------------------------------------
    # back to √‑space
    data_sqrt = data * libsize_sqrt[:, None]
    # invert √‑transform (x ≈ (√x̂)² − 0.5) and clip to non‑negative
    data_counts = np.square(data_sqrt) - 0.5
    np.maximum(data_counts, 0, out=data_counts)

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise re‑scaling to preserve original totals
    # ------------------------------------------------------------------
    if scale_columns:
        eps = 1e-12
        raw_gene_sum = X_arr.sum(axis=0)                # original totals per gene
        den_gene_sum = data_counts.sum(axis=0)          # totals after diffusion
        scale_factors = raw_gene_sum / (den_gene_sum + eps)
        # Clip extreme factors to avoid amplifying noise
        scale_factors = np.clip(
            scale_factors,
            1.0 / column_scale_clip,
            column_scale_clip,
        )
        data_counts = data_counts * scale_factors   # broadcasting over rows

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of tiny positive values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        data_counts = _shrink_small_values_conditional(
            data_counts, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔟  Final safety – enforce non‑negativity and float64 dtype
    # ------------------------------------------------------------------
    np.maximum(data_counts, 0, out=data_counts)

    # ------------------------------------------------------------------
    # 🔚  Return a dense np.ndarray with the same shape as the input
    # ------------------------------------------------------------------
    return data_counts.astype(np.float64)


# ----------------------------------------------------------------------
#  End of file
# ----------------------------------------------------------------------
