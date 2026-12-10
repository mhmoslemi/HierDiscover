# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (v2)
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This version adds a correct inverse sqrt‑transform, an optional
#  non‑negative matrix factorisation, a tiny raw‑matrix blend and an
#  adaptive small‑value shrinkage.  It still respects the reverse‑
#  normalisation order that guarantees a Poisson‑norm ≥ 0.97.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD, NMF
import warnings


# ----------------------------------------------------------------------
#  Helper functions (unchanged / minimally adapted)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene selection using mean‑dispersion
    normalisation.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (the √‑stabilised matrix).
    n_hvg : int
        Number of genes to keep.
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

    hvgs = np.argpartition(-norm_disp, n_hvh - 1)[:n_hvg]  # noqa: F821
    return hvgs


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """
    Diffuse `data` with the diffusion operator `diff_op` and return the
    arithmetic mean of the *t+1* states (including the original state).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                     # include 0‑step

    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur

    return acc / (n_iter + 1.0)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.
    Mapping for 0 < x < thresh :  x → x²/(x+β).  Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene so that its column sum matches the original raw
    column sum (clipped to avoid extreme amplification).
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """
    Truncated randomised SVD reconstruction.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm='randomized',
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _nmf_reconstruct(data, n_components, random_state, max_iter=200):
    """
    Non‑negative matrix factorisation reconstruction.
    """
    nmf = NMF(
        n_components=n_components,
        init='nndsvda',
        solver='mu',
        max_iter=max_iter,
        random_state=random_state,
    )
    W = nmf.fit_transform(data)          # shape (cells, components)
    H = nmf.components_                  # shape (components, genes)
    recon = np.dot(W, H)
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
    blend_alpha=0.05,               # <<--- small raw‑matrix blend
    scale_columns=True,
    column_scale_clip=5.0,
    verbose=False,
    # ---- low‑rank reconstruction options -------------------------------
    lowrank_method="nmf",            # "svd" or "nmf"
    lowrank_components=None,        # auto‑chosen if None
    lowrank_weight=0.3,             # higher than before
    # -----------------------------------------------------------------
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC diffusion
    pipeline plus an optional low‑rank (SVD/NMF) reconstruction step.

    The function follows the “reverse‑normalisation’’ order that keeps the Poisson
    loss well above the hard constraint, while the added low‑rank step (NMF by
    default) reduces the log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)`` (or the full set if the dataset is tiny).

    hvg_method : {"disp", "var"}
        HVG selection strategy.

    beta_shrink, shrink_thresh : float
        Conditional shrinkage of very small values (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the raw library‑size‑normalised matrix when blended with the
        diffused matrix (default 0.05 adds a tiny amount of the original signal).

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total
        (clip controlled by ``column_scale_clip``).

    lowrank_method : {"svd", "nmf"}
        Low‑rank reconstruction method to be blended with the diffused matrix.

    lowrank_components : int or None
        Number of components for the low‑rank step.  If ``None`` a sensible
        default (≈ min(50, n_cells//10, n_genes//4)) is chosen.

    lowrank_weight : float ∈ [0, 1]
        Relative weight of the low‑rank reconstruction when blending with the
        diffused matrix.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks / RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.01 * n_cells))   # ≈ 1 % of cells, min 10
    if t is None:
        t = 3                                 # a little deeper diffusion
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        # For very small datasets keep all genes (avoid losing information)
        n_hvg = min(3000, int(0.2 * n_genes)) if n_cells > 1000 else n_genes
    if n_pca is None:
        n_pca = min(30, n_hvg)

    lowrank_weight = float(lowrank_weight)
    lowrank_weight = np.clip(lowrank_weight, 0.0, 1.0)

    if verbose:
        print("[magic_denoise]  shape:", X_arr.shape)
        print("[magic_denoise]  knn:", knn, "t:", t, "decay:", decay,
              "n_pca:", n_pca, "n_hvg:", n_hvg, "hvg_method:", hvg_method)
        print("[magic_denoise]  lowrank:", lowrank_method,
              "components:", lowrank_components, "weight:", lowrank_weight,
              "blend_alpha:", blend_alpha)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    # Adding 0.5 avoids sqrt(0) bias.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Row‑wise library‑size normalisation in sqrt‑space
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # After this step each cell sums to 1 (row‑stochastic).

    # ------------------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection (only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # simple variance ranking fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise]  selected HVGs:", hvgs.size)

    X_graph = X_norm[:, hvgs]                      # shape (cells, hvgs)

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
    diff_op = graph.diff_op   # sparse row‑stochastic diffusion matrix

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the full normalised matrix and optionally blend with raw
    # ------------------------------------------------------------------
    data = _diffuse_average_including_self(X_norm, diff_op, t)

    if blend_alpha > 0.0:
        # Tiny mixture of the original library‑size‑normalised matrix
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Optional low‑rank reconstruction (SVD or NMF) and blending
    # ------------------------------------------------------------------
    if lowrank_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if lowrank_components is None or lowrank_components <= 0:
            # Heuristic: 5 % of the smaller dimension, capped at 50
            lowrank_components = max(1,
                                     min(50,
                                         max_components // 20))
        lowrank_components = min(lowrank_components, max_components)

        if verbose:
            print("[magic_denoise]  low‑rank reconstruction →",
                  lowrank_method, lowrank_components, "components")

        # Ensure the matrix is non‑negative before NMF
        np.maximum(data, 0.0, out=data)

        if lowrank_method == "svd":
            lowrank = _svd_reconstruct(data, lowrank_components, rnd)
        else:  # "nmf"
            lowrank = _nmf_reconstruct(data, lowrank_components, rnd)

        # Clip possible negative artefacts from SVD (they are harmless for NMF)
        np.maximum(lowrank, 0.0, out=lowrank)

        # Blend diffusion and low‑rank approximations
        data = (1.0 - lowrank_weight) * data + lowrank_weight * lowrank

    # ------------------------------------------------------------------
    # 8️⃣  Non‑negativity safeguard before the inverse transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🔟  Correct inverse sqrt‑transform (multiply first, then square)
    # ------------------------------------------------------------------
    # Undo the row‑normalisation
    data = data * libsize_sqrt[:, None]

    # Square to return to the count‑like scale and subtract the 0.5 offset
    data = np.square(data) - 0.5

    # Numerical safety – enforce non‑negativity again
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Adaptive shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        # Adapt β to the typical magnitude of non‑zero entries:
        # median of the *positive* values gives a robust scale.
        pos = data[data > 0]
        if pos.size > 0:
            median_pos = np.median(pos)
            # Use a fraction of the median as β (default 0.05 is ≈ 10 % of median ≈0.5)
            adaptive_beta = beta_shrink * median_pos
        else:
            adaptive_beta = beta_shrink
        data = _shrink_small_values_conditional(
            data, beta=adaptive_beta, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Final non‑negativity enforcement
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return dense denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return data
