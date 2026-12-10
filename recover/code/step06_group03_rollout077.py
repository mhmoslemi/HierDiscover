import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# ----------------------------------------------------------------------
#  Helper functions (unchanged, plus a new weighted diffusion)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like HVG selection on a (cells × genes) matrix."""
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
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """Equal‑weight average of the original state and the `n_iter` diffusion steps."""
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                     # step 0 (the original matrix)
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1.0)


def _diffuse_average_weighted(data, diff_op, n_iter: int, weight_scheme: str = "linear"):
    """
    Weighted average of diffusion states.

    *linear* – weights = 1, 2, …, t+1 (later steps get more weight).  
    *exp*    – geometric decay (default decay = 0.7).  
    Any other value falls back to equal weighting.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    if weight_scheme == "linear":
        weights = np.arange(1, n_iter + 2, dtype=np.float64)  # 1 … t+1
    elif weight_scheme == "exp":
        decay = 0.7
        weights = decay ** np.arange(n_iter + 1, dtype=np.float64)
        # give larger weight to later steps → reverse the array
        weights = weights[::-1]
    else:  # equal weighting
        weights = np.ones(n_iter + 1, dtype=np.float64)

    acc = cur * weights[0]
    total_w = weights[0]

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        w = weights[i]
        acc += cur * w
        total_w += w

    return acc / total_w


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Compress values 0 < x < thresh with x → x²/(x+β)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """Rescales each gene to reproduce its original column sum (clipped)."""
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)
    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """Cheap randomised truncated SVD reconstruction."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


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
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=5.0,
    verbose=False,
    # --------- new arguments (low‑rank & weighted diffusion) ---------
    use_svd=True,
    svd_components=50,
    svd_weight=0.30,
    diffuse_weight_scheme="linear",
    # -----------------------------------------------------------------
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion plus a cheap
    low‑rank reconstruction.  The default parameters are tuned for the PBMC
    benchmark and respect the hard Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes for graph construction
        (default: min(4000, 0.3 · n_genes)).

    hvg_method : {"disp", "var"}
        HVG selection strategy – “disp” (default) uses mean‑dispersion,
        “var” uses simple variance ranking.

    beta_shrink, shrink_thresh : float
        Conditional shrinkage of very small positive entries (helps Poisson).

    blend_alpha : float ∈ [0, 1]
        Extra blending weight between the diffused matrix and the
        library‑size‑normalised input.

    scale_columns : bool, default True
        Rescale each gene to reproduce its original raw column sum
        (clipping factor given by ``column_scale_clip``).

    column_scale_clip : float, default 5.0
        Maximal absolute multiplicative factor for the column‑wise rescaling.

    use_svd : bool, default True
        Perform a low‑rank reconstruction of the √‑normalised diffused
        matrix and blend it with the diffused matrix.

    svd_components : int, default 50
        Number of singular vectors kept in the SVD step.

    svd_weight : float ∈ [0, 1], default 0.30
        Relative weight of the SVD reconstruction when blending.

    diffuse_weight_scheme : {"linear", "exp", "equal"}
        Weighting scheme for the diffusion averaging (default = "linear").

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  RNG & basic checks
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # dense view (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.01 * n_cells))          # ≈1 % of cells, min 10
    if t is None:
        t = 3                                        # a bit deeper diffusion
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn, "t:", t,
              "n_pca:", n_pca, "decay:", decay, "n_hvg:", n_hvg,
              "svd:", use_svd, "svd_components:", svd_components,
              "svd_weight:", svd_weight, "diffuse_scheme:", diffuse_weight_scheme)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt (Anscombe‑like) transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt space* (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, target_sum=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (performed on the normalised sqrt matrix)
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
        print("[magic_denoise]  HVG count :", hvgs.size)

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
    diff_op = graph.diff_op        # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data – weighted averaging
    # ------------------------------------------------------------------
    if diffuse_weight_scheme == "equal":
        data = _diffuse_average_including_self(X_norm, diff_op, t)
    else:
        data = _diffuse_average_weighted(
            X_norm, diff_op, t, weight_scheme=diffuse_weight_scheme
        )

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank (SVD) reconstruction & blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        svd_components = int(svd_components)
        if svd_components <= 0:
            svd_components = max(1, max_components // 2)
        elif svd_components > max_components:
            svd_components = max(1, max_components)

        if verbose:
            print("[magic_denoise]  SVD –", svd_components, "components")

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        # blend diffusion result with the low‑rank approximation
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  Optional extra blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣  Enforce non‑negativity before the inverse transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🔟  Inverse sqrt transform + restore the original per‑cell library scale
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)²  → approx counts+0.5
    data = data * libsize_sqrt[:, None]       # bring back the original sqrt‑library size
    data = np.maximum(data - 0.5, 0.0)         # undo the +0.5 offset used in the forward sqrt

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑wise rescaling to preserve raw column totals (optional)
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return the denoised matrix (same shape as the input)
    # ------------------------------------------------------------------
    return data
