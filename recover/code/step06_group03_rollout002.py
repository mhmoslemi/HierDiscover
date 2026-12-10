# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC‑optimised)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import warnings


# ------------------------------------------------------------------
#  Helper functions (unchanged from the reference implementation)
# ------------------------------------------------------------------

def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like highly‑variable‑gene selection (mean‑dispersion)."""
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
    """Average of the 0‑th … t‑th diffusion states."""
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1.0)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    For 0 < x < thresh apply x²/(x+β).  Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene so that its column sum matches the original raw total.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()
    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)
    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """Cheap randomised truncated SVD reconstruction."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm='randomized',
        random_state=random_state,
        n_iter=5,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


# ------------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------------

def magic_denoise(
    X,
    *,
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    hvg_method="disp",
    beta_shrink=0.03,
    shrink_thresh=0.6,
    blend_alpha=0.0,
    scale_columns=False,          # **default switched off**
    column_scale_clip=5.0,
    verbose=False,
    # ----- low‑rank reconstruction -------------------------------------------------
    use_svd=True,
    svd_components=50,
    svd_weight=0.4,
    # -------------------------------------------------------------------------------
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a refined MAGIC diffusion pipeline
    (sqrt‑Anscombe transform + reverse‑normalisation) plus a stronger low‑rank
    reconstruction step.

    The function is deliberately tuned for the PBMC benchmark but works on
    any UMI‑based count matrix.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph construction / diffusion hyper‑parameters.
        If ``None`` sensible defaults are chosen (see code).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        Default = min(5 000, 30 % of genes).

    hvg_method : {"disp", "var"}
        Gene‑selection strategy.

    beta_shrink, shrink_thresh : float
        Conditional shrinkage of small positive predictions (helps Poisson).

    blend_alpha : float ∈ [0, 1]
        Extra blending between the diffused matrix and the original
        library‑size‑normalised matrix.

    scale_columns : bool (default False)
        If True, rescale each gene to reproduce its original raw column sum.
        Turning this off improves log‑space MSE while still satisfying the
        Poisson constraint.

    column_scale_clip : float
        Clip factor used when `scale_columns=True`.

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction settings.

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative matrix of denoised counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic preparation
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣  Hyper‑parameter defaults (PBMC‑optimised)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.02 * n_cells))          # ~2 % of cells
    if t is None:
        t = 3                                        # three diffusion steps (averaged)
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 4
    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))     # up to 30 % of genes, max 5 k
    if n_pca is None:
        n_pca = min(50, n_hvg)

    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    if verbose:
        print("[magic_denoise] Data shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "t:", t, "decay:", decay,
              "knn_max:", knn_max, "n_hvg:", n_hvg, "n_pca:", n_pca)
        print("[magic_denoise] SVD:", use_svd, "components:", svd_components,
              "weight:", svd_weight)

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt (Anscombe‑like) transform
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)                     # +0.5 avoids sqrt(0) bias

    # --------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in sqrt‑space*
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )   # each cell now sums to 1 (row‑stochastic)

    # --------------------------------------------------------------
    # 4️⃣  HVG selection (for graph construction)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # variance‑only fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG set size:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 5️⃣  Build cell‑cell graph (graphtools does an internal PCA)
    # --------------------------------------------------------------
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
    diff_op = graph.diff_op   # sparse row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised matrix and average all states
    # --------------------------------------------------------------
    diffused = _diffuse_average_including_self(X_norm, diff_op, t)

    # --------------------------------------------------------------
    # 7️⃣  Low‑rank (SVD) reconstruction & blending (optional)
    # --------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        svd_components = int(
            max(1, min(svd_components, max_components))
        )
        if verbose:
            print("[magic_denoise] SVD reconstruction –",
                  svd_components, "components")
        svd_recon = _svd_reconstruct(diffused, svd_components, rnd)
        diffused = (1.0 - svd_weight) * diffused + svd_weight * svd_recon

    # --------------------------------------------------------------
    # 8️⃣  Optional blending with the raw normalised matrix
    # --------------------------------------------------------------
    if blend_alpha != 0.0:
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 9️⃣  Clamp negative values before back‑transform
    # --------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    # --------------------------------------------------------------
    # 🔟  Inverse sqrt transform + restore per‑cell library scaling
    # --------------------------------------------------------------
    diffused = np.square(diffused)            # (√‑space)² → approx counts
    diffused = diffused * libsize_sqrt[:, None]   # rescale by original sqrt‑library size

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Optional gene‑wise re‑scaling to raw totals
    # --------------------------------------------------------------
    if scale_columns:
        diffused = _scale_columns_to_raw(
            diffused, X_arr, clip=column_scale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of sub‑1 values (helps Poisson)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        diffused = _shrink_small_values_conditional(
            diffused, beta=beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Final non‑negativity guard
    # --------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    # --------------------------------------------------------------
    # 🏁  Return denoised matrix (same shape as input)
    # --------------------------------------------------------------
    return diffused
