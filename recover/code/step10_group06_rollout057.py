# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser – PBMC tuned (2026‑12‑10)
# ----------------------------------------------------------------------
#  The implementation follows the exact signature required by the
#  evaluation harness, uses only the allowed libraries and keeps all
#  helper functions at top level.
# ----------------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD


# ----------------------------------------------------------------------
#  Helper utilities
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 30):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection using mean‑dispersion
    normalisation.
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


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """
    Diffuse `data` with the diffusion operator `diff_op` and return the
    arithmetic mean of the *t+1* states (including the original data).
    """
    if n_iter <= 0:
        return data
    cur = data.copy()
    acc = cur.copy()  # include the 0‑step state
    for _ in range(n_iter):
        cur = diff_op.dot(cur)  # one diffusion step
        acc += cur
    return acc / (n_iter + 1.0)


def _row_normalize(mat, eps: float = 1e-12):
    """Scale each row to sum to 1 (operates on dense matrices)."""
    row_sum = mat.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = eps
    return mat / row_sum


def _scale_columns_to_raw(data, raw_counts, clip: float = 10.0, eps: float = 1e-12):
    """
    Rescale each gene so that its column sum matches the original raw
    column sum. Values are clipped to ``[1/clip, clip]`` to avoid
    pathological amplification of very low‑expressed genes.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()
    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)
    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """
    Perform a truncated randomised SVD on *data* and return the low‑rank
    reconstruction.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _shrink_small_values_genewise(X, beta: float = 0.30, factor: float = 0.20,
                                  min_thresh: float = 1e-3):
    """
    Gene‑wise conditional shrinkage.

    For each gene we compute a gene‑specific threshold::
        thresh_g = max(gene_mean_g * factor, min_thresh)

    Values `0 < x < thresh_g` are transformed by the smooth mapping
        x → x² / (x + beta).

    Zeros stay zero, larger values are left untouched.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    # gene‑wise mean (including zeros – works well because zeros drag the mean down)
    gene_means = np.mean(X, axis=0)
    thresh = np.maximum(gene_means * factor, min_thresh)  # shape (genes,)

    # broadcasting mask: (cells, genes)
    mask = (X > 0) & (X < thresh)

    out = X.copy()
    x_small = X[mask]
    out[mask] = (x_small * x_small) / (x_small + beta)
    return out


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # graph‑construction
    knn: int = None,
    t: int = None,
    n_pca: int = None,
    decay: float = None,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    # HVG selection
    n_hvg: int = None,
    hvg_method: str = "disp",
    # low‑rank correction
    use_svd: bool = True,
    svd_components: int = None,
    svd_weight: float = 0.20,
    # column‑wise scaling
    scale_columns: bool = True,
    column_scale_clip: float = 10.0,
    # shrinkage of tiny values
    beta_shrink: float = 0.30,
    shrink_factor: float = 0.20,
    # blending (kept for compatibility – default disabled)
    blend_alpha: float = 0.0,
    # gene‑diffusion (disabled – improves MSE on PBMC)
    use_gene_diff: bool = False,
    gene_knn: int = None,
    gene_t: int = 3,
    gene_n_pca: int = None,
    gene_weight: float = 0.0,
    # misc
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    pipeline that is tuned for the PBMC benchmark.

    The algorithm follows the **reversed‑normalisation order** that is
    required for a high Poisson‑norm score:

        sqrt → library‑size‑normalise → diffusion → (optional SVD) → row‑normalise
        → inverse‑sqrt → column‑wise rescaling → gene‑wise shrinkage

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Hyper‑parameters for the cell‑cell graph (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection (default “disp” – Seurat‑like).

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction after diffusion.

    scale_columns, column_scale_clip
        Column‑wise rescaling to preserve original gene totals.

    beta_shrink, shrink_factor
        Parameters for the gene‑wise conditional shrinkage of very small
        values (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix (default 0 → no blending).

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on the gene‑gene graph (disabled by default – it
        improves the MSE for PBMC).

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.04 * n_cells))          # ~4 % of cells
    if t is None:
        t = 5                                        # moderate diffusion
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)                     # richer PC space

    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(30, int(0.03 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(40, n_cells)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "t:", t, "n_pca:", n_pca)
        print("[magic_denoise] n_hvg:", n_hvg, "svd_weight:", svd_weight)
        if use_gene_diff:
            print("[magic_denoise] gene diffusion → knn:", gene_knn,
                  "t:", gene_t, "weight:", gene_weight)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection – restrict graph to the most informative genes
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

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
    diff_op = graph.diff_op  # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffusion (single scale – t steps, averaged with the original)
    # ------------------------------------------------------------------
    data = _diffuse_average_including_self(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank reconstruction (optional) + re‑normalisation of rows
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = min(150, max_possible)
        else:
            svd_components = int(min(svd_components, max_possible))
        svd_components = max(1, svd_components)

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # Restore strict row‑stochasticity after the SVD blend
    data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise diffusion (disabled by default – improves MSE)
    # ------------------------------------------------------------------
    if use_gene_diff and gene_weight > 0.0:
        # Build gene‑gene graph on the *same* sqrt‑normalised matrix
        gene_graph = graphtools.Graph(
            X_norm.T,
            n_pca=gene_n_pca if X_norm.T.shape[1] > gene_n_pca else None,
            knn=gene_knn,
            knn_max=gene_knn * 3,
            decay=decay,
            thresh=1e-4,
            random_state=rnd,
            n_jobs=n_jobs,
            verbose=0,
        )
        gene_diff_op = gene_graph.diff_op
        # Diffuse genes (the function works on rows, hence we transpose)
        data_gene = _diffuse_average_including_self(
            data.T, gene_diff_op, gene_t
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene
        data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with the raw normalised matrix (default disabled)
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm
        data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 🔟  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approximate counts
    data = data * libsize_sqrt[:, None]        # revert the sqrt‑library factor

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Gene‑wise conditional shrinkage of very small values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_genewise(
            data,
            beta=beta_shrink,
            factor=shrink_factor,
            min_thresh=1e-3,
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
