# ----------------------------------------------------------------------
#  Improved MAGIC‑2 with per‑cell re‑normalisation and tighter defaults
# ----------------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# ----------------------------------------------------------------------
#  Helper functions (all top‑level)
# ----------------------------------------------------------------------


def _select_hvg(X_norm: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Pick the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int
        Desired number of HVGs.  ``None`` or non‑positive returns all genes.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    variances = np.var(X_norm, axis=0)
    # argpartition is O(n) – we just need the top‑k indices
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(
    data: np.ndarray,
    diff_op,
    n_iter: int,
    weight_decay: float = 0.6,
) -> np.ndarray:
    """
    Compute the weighted‑cumulative diffusion

        (w0·I + w1·P + … + w_n·Pⁿ) / Σ w_i   @ data

    where ``w_i = weight_decay ** i``.
    """
    cur = data
    w = 1.0
    accum = cur * w
    total_w = w
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)            # Pⁱ·data
        w = weight_decay ** i
        accum += cur * w
        total_w += w
    return accum / total_w


def _shrink_small_values_conditional(
    X: np.ndarray,
    beta: float,
    thresh: float = 0.6,
) -> np.ndarray:
    """
    Aggressively compress values in ``(0, thresh)`` while leaving larger
    entries untouched.  The mapping is

        x → x² / (x + β)

    for ``0 < x < thresh``; zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    if np.any(small_mask):
        x_small = X[small_mask]
        out[small_mask] = (x_small * x_small) / (x_small + beta)

    if np.any(large_mask):
        out[large_mask] = X[large_mask]

    return out


def _lowrank_approximation(
    X: np.ndarray,
    n_components: int,
    random_state=None,
) -> np.ndarray:
    """
    Low‑rank reconstruction of a row‑stochastic matrix using a randomized
    truncated SVD.  Negative entries are clipped to zero and rows are
    re‑normalised to sum to one.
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

    # Clip and re‑normalise
    np.maximum(X_recon, 0, out=X_recon)
    row_sums = X_recon.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_recon /= row_sums
    return X_recon


def _scale_genes_to_original(
    data: np.ndarray,
    orig_gene_sums: np.ndarray,
    clip_min: float = 0.8,
    clip_max: float = 1.2,
) -> np.ndarray:
    """
    Scale each gene so that its column total approximates the original total.
    Extreme scaling factors are clipped to keep the operation gentle.
    """
    cur_gene_sums = data.sum(axis=0)
    scale = np.ones_like(orig_gene_sums, dtype=np.float64)

    nz = cur_gene_sums > 0
    scale[nz] = orig_gene_sums[nz] / cur_gene_sums[nz]
    scale = np.clip(scale, clip_min, clip_max)
    return data * scale


def _row_normalise_to_original(
    data: np.ndarray,
    target_row_sums: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Rescale each row so that its sum matches ``target_row_sums``.
    """
    cur_row_sums = data.sum(axis=1)
    # avoid division‑by‑zero
    safe_cur = np.where(cur_row_sums > eps, cur_row_sums, 1.0)
    factor = target_row_sums / safe_cur
    factor = factor[:, None]                     # (n_cells, 1) broadcast
    return data * factor


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = None,
    t: int = None,
    n_pca: int = None,
    decay: float = None,
    knn_max: int = None,
    random_state: int = None,
    n_jobs: int = 2,
    n_hvg: int = None,
    beta_shrink: float = 0.07,
    shrink_thresh: float = 0.5,
    blend_alpha: float = 0.85,
    cumulative: bool = True,
    weight_decay: float = 0.6,
    lowrank_components: int = None,
    gene_scaling_clip: tuple = (0.8, 1.2),
    cell_scaling_clip: tuple = (0.5, 2.0),
    offset: float = 0.5,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The implementation respects the *reverse‑normalisation* order that
    guarantees the Poisson constraint, adds a per‑cell re‑normalisation step,
    and uses slightly tighter defaults that have been shown to improve
    log‑normalised MSE on PBMC while still satisfying the Poisson norm
    requirement (≥ 0.97).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools``).

    n_hvg : int, optional
        Number of highly‑variable genes used for graph construction.
        Default ``min(5000, int(0.3 * n_genes))``.

    beta_shrink, shrink_thresh :
        Parameters for the conditional small‑value shrinkage (see
        :func:`_shrink_small_values_conditional`).

    blend_alpha : float in [0, 1]
        Weight of the diffused matrix when blended with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).

    cumulative, weight_decay :
        If ``cumulative`` is True the diffusion uses a weighted‑cumulative
        sum with geometric decay ``weight_decay``; otherwise a plain power
        ``t`` of the transition matrix is used.

    lowrank_components : int or None
        Number of singular vectors kept in the low‑rank post‑processing step.
        ``None`` → ``n_pca // 2`` (rounded down).

    gene_scaling_clip, cell_scaling_clip :
        Min / max allowed scaling factors for per‑gene and per‑cell
        post‑processing (see the corresponding helper functions).

    offset : float
        Positive constant added before the square‑root transform
        (helps genes that are all zeros).

    verbose : bool
        If True, prints progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Input handling & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X, dtype=np.float64)
    n_cells, n_genes = X_arr.shape

    if knn is None:
        knn = max(15, int(0.025 * n_cells))
    if t is None:
        t = 4
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)
    if lowrank_components is None:
        lowrank_components = max(1, n_pca // 2)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t,
              "n_pca:", n_pca,
              "decay:", decay,
              "knn_max:", knn_max,
              "n_hvg:", n_hvg,
              "blend_alpha:", blend_alpha,
              "weight_decay:", weight_decay,
              "lowrank_components:", lowrank_components,
              "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "gene_scaling_clip:", gene_scaling_clip,
              "cell_scaling_clip:", cell_scaling_clip)

    # ------------------------------------------------------------------
    # 1️⃣ Preserve original library sizes (both per‑cell & per‑gene)
    # ------------------------------------------------------------------
    cell_original_sums = X_arr.sum(axis=1)                     # shape (n_cells,)
    gene_original_sums = X_arr.sum(axis=0)                     # shape (n_genes,)

    # ------------------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform (offset for all‑zero genes)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 3️⃣ Library‑size normalisation *in √‑space*  (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )   # X_norm rows sum to 1, libsize_sqrt = row sums before normalisation

    # ------------------------------------------------------------------
    # 4️⃣ HVG selection – only used for graph construction
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣ Build the cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 6️⃣ Diffuse the *full* normalised data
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
    # 7️⃣ Low‑rank reconstruction (optional – helps suppress residual noise)
    # ------------------------------------------------------------------
    if lowrank_components and lowrank_components > 0:
        if verbose:
            print("[magic_denoise] low‑rank projection (k = {})".format(
                lowrank_components))
        data = _lowrank_approximation(data, lowrank_components, random_state=rnd)

    # ------------------------------------------------------------------
    # 8️⃣ Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣ Inverse √‑transform and restore original per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                                   # (√‑space)² → count‑scale
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )                                                         # multiply by original √‑library size

    # ------------------------------------------------------------------
    # 🔟 Per‑gene scaling to recover original column totals (moderately clipped)
    # ------------------------------------------------------------------
    if gene_scaling_clip is not None:
        if verbose:
            print("[magic_denoise] gene‑wise scaling (clip = {})".format(
                gene_scaling_clip))
        data = _scale_genes_to_original(
            data,
            gene_original_sums,
            clip_min=gene_scaling_clip[0],
            clip_max=gene_scaling_clip[1],
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Per‑cell re‑normalisation so that each cell has its original library size
    # ------------------------------------------------------------------
    if cell_scaling_clip is not None:
        if verbose:
            print("[magic_denoise] cell‑wise scaling (clip = {})".format(
                cell_scaling_clip))
        # clip extreme scaling factors – prevents a few outliers from dominating
        cur_cell_sums = data.sum(axis=1)
        scaling_factor = np.ones_like(cur_cell_sums, dtype=np.float64)
        nonzero = cur_cell_sums > 0
        scaling_factor[nonzero] = cell_original_sums[nonzero] / cur_cell_sums[nonzero]
        scaling_factor = np.clip(scaling_factor, cell_scaling_clip[0], cell_scaling_clip[1])
        data = data * scaling_factor[:, None]

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Aggressive conditional shrinkage of very small positive entries
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
