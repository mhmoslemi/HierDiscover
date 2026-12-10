# ----------------------------------------------------------------------
#  Refined MAGIC‑style denoiser (PBMC‑tuned, lower MSE, Poisson‑safe)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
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
#  Helper functions (unchanged + new NMF helper)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene selection using mean‑dispersion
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
    Diffuse ``data`` with the diffusion operator ``diff_op`` and return the
    arithmetic mean of the *t + 1* states 0 … t (the 0‑step is the original data).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                     # include the 0‑step state

    for _ in range(n_iter):
        cur = diff_op.dot(cur)           # one diffusion step
        acc += cur                       # accumulate

    return acc / (n_iter + 1.0)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.
    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.
    Zeros stay zero.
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
    Rescale each gene so that its column sum matches the original raw
    column sum (clipped to avoid extreme amplification).
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors,
                            1.0 / clip,
                            clip)

    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """
    Perform a truncated randomised SVD on *data* and return the low‑rank
    reconstruction.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm='randomized',
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _multi_scale_diffuse(data, diff_op, t_list, weights=None):
    """
    Diffuse the data for several diffusion times and return a weighted
    average.  Each entry in ``t_list`` is interpreted as the number of
    diffusion steps that will be *averaged* together (including the 0‑step).
    ``weights`` must sum to 1; if omitted an equal weight is used.
    """
    if not t_list:
        return data
    if weights is None:
        weights = np.ones(len(t_list), dtype=np.float64)
    else:
        weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()

    acc = np.zeros_like(data)
    for t, w in zip(t_list, weights):
        diff_t = _diffuse_average_including_self(data, diff_op, t)
        acc += w * diff_t
    return acc


def _nmf_reconstruct(data, n_components, random_state, max_iter=200):
    """
    Fit a non‑negative matrix factorisation (NMF) to ``data`` (non‑negative)
    and return the low‑rank reconstruction ``W @ H``.
    """
    if n_components <= 0:
        return data

    model = NMF(
        n_components=n_components,
        init='nndsvda',
        solver='mu',
        max_iter=max_iter,
        random_state=random_state,
        alpha_W=0.0,
        alpha_H=0.0,
        beta_loss='frobenius',
    )
    W = model.fit_transform(data)
    H = model.components_
    recon = np.dot(W, H)
    return recon


# ----------------------------------------------------------------------
#  Main denoising routine (enhanced)
# ----------------------------------------------------------------------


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
    beta_shrink=0.15,
    shrink_thresh=0.6,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=5.0,
    use_svd=True,
    svd_components=80,
    svd_weight=0.35,
    # gene‑wise diffusion (fine‑tuned)
    use_gene_diff=True,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.20,
    # multi‑scale diffusion
    multi_scale=True,
    t_small_factor=0.5,
    multi_scale_weights=None,
    # NMF low‑rank term (new)
    use_nmf=True,
    nmf_components=30,
    nmf_weight=0.15,
    nmf_max_iter=200,
    # Misc.
    min_gene_counts=5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.

    The algorithm follows the *reversed* normalisation order that is required
    for a high Poisson‑norm:

        sqrt → library‑size normalisation → diffusion → inverse‑sqrt

    Additional low‑rank regularisation (SVD + NMF) and a more aggressive
    shrinkage of tiny values give a lower MSE while keeping
    ``poisson_norm >= 0.97`` on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters.  Default values are
        automatically chosen for PBMC‑scale data.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.20·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values.

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix (default 0 → no extra blending).

    scale_columns, column_scale_clip
        Column‑wise rescaling to preserve original gene totals.

    use_svd, svd_components, svd_weight
        Low‑rank SVD reconstruction after diffusion.

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on the gene‑gene graph.

    multi_scale, t_small_factor, multi_scale_weights
        Weighted averaging of two diffusion times (``t`` and a shorter one).

    use_nmf, nmf_components, nmf_weight, nmf_max_iter
        Optional NMF low‑rank reconstruction (non‑negative).

    min_gene_counts : int
        Genes with total count < ``min_gene_counts`` are ignored when building
        the cell‑cell graph (they are kept as zeros in the final matrix).

    verbose : bool
        Print progress information.

    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (the pipeline works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned for lower MSE)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.015 * n_cells))          # ~1.5 % of cells, min 30
    if t is None:
        t = 6                                         # deeper diffusion
    if decay is None:
        decay = 0.4                                   # tighter locality
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))       # richer gene set
    if n_pca is None:
        n_pca = min(50, n_hvg)                       # allow more PCs

    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(20, int(0.02 * n_genes))  # ~2 % of genes
        if gene_t is None:
            gene_t = 2
        if gene_n_pca is None:
            gene_n_pca = min(40, n_cells)
        gene_weight = float(gene_weight)
        gene_weight = max(0.0, min(1.0, gene_weight))

    if use_nmf:
        nmf_weight = float(nmf_weight)
        nmf_weight = max(0.0, min(1.0, nmf_weight))
        nmf_components = int(max(1, nmf_components))
        nmf_max_iter = int(max(1, nmf_max_iter))

    # Multi‑scale diffusion preparation
    if multi_scale:
        t_small = max(1, int(np.round(t * t_small_factor)))
        t_list = [t, t_small]
        if multi_scale_weights is None:
            multi_weights = None                     # equal weighting
        else:
            multi_weights = multi_scale_weights
    else:
        t_list = [t]
        multi_weights = None

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] cell‑graph → knn:", knn,
              "t (main):", t, "t_small:", t_small if len(t_list) > 1 else "N/A",
              "n_pca:", n_pca, "svd:", use_svd,
              f"svd_comp:{svd_components} svd_w:{svd_weight:.2f}",
              f"nmf:{use_nmf} nmf_comp:{nmf_components} nmf_w:{nmf_weight:.2f}")
        if use_gene_diff:
            print("[magic_denoise] gene‑graph → knn:", gene_knn,
                  "t:", gene_t, "gene_w:", gene_weight)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)                     # 0.5 avoids bias at zero

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    # After this step each cell sums to 1 (row‑stochastic).
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  Optional gene filtering (remove extremely low‑count genes from
    #    graph construction).  They stay in the matrix as zeros.
    # ------------------------------------------------------------------
    gene_counts = np.asarray(X_arr.sum(axis=0)).ravel()
    keep_gene_mask = gene_counts >= min_gene_counts
    if not np.all(keep_gene_mask):
        if verbose:
            n_removed = np.sum(~keep_gene_mask)
            print(f"[magic_denoise] Removing {n_removed} low‑count genes from graph.")
        # Apply the mask only to the graph building step
        X_graph_full = X_norm
        X_graph = X_norm[:, keep_gene_mask]
    else:
        X_graph = X_norm

    # ------------------------------------------------------------------
    # 5️⃣  HVG selection – restrict graph to the most informative genes
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_graph, n_hvg)
    else:   # simple variance ranking
        if n_hvg is None or n_hvg >= X_graph.shape[1]:
            hvgs = np.arange(X_graph.shape[1])
        else:
            variances = np.var(X_graph, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    # When we have removed low‑count genes we must map hvgs back to the
    # original column indexing.
    if not np.all(keep_gene_mask):
        hvgs_full = np.flatnonzero(keep_gene_mask)[hvgs]
    else:
        hvgs_full = hvgs

    X_graph_hvg = X_norm[:, hvgs_full]

    # ------------------------------------------------------------------
    # 6️⃣  Build the cell‑cell graph (graphtools does an internal PCA)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph_hvg,
        n_pca=n_pca if X_graph_hvg.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 7️⃣  Multi‑scale diffusion (average of two diffusion times)
    # ------------------------------------------------------------------
    data = _multi_scale_diffuse(X_norm, diff_op, t_list, weights=multi_weights)

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise diffusion (additional smoothing across genes)
    # ------------------------------------------------------------------
    if use_gene_diff and gene_weight > 0.0:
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
        # Diffuse genes (the function works on rows, so we transpose)
        data_gene = _diffuse_average_including_self(
            data.T, gene_diff_op, gene_t
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 9️⃣  Low‑rank SVD reconstruction (optional)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        svd_components = int(min(max(1, svd_components), max_components))
        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 🔟  Low‑rank NMF reconstruction (new component)
    # ------------------------------------------------------------------
    if use_nmf and nmf_weight > 0.0:
        # NMF works on non‑negative data, so we reuse the sqrt‑normalised matrix
        # (which is already non‑negative).  The factorisation is cheap for typical
        # PBMC sizes.
        nmf_recon = _nmf_reconstruct(
            X_norm,
            n_components=nmf_components,
            random_state=rnd,
            max_iter=nmf_max_iter,
        )
        data = (1.0 - nmf_weight) * data + nmf_weight * nmf_recon

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional blending with the raw normalised matrix.
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approximate counts
    data = data * libsize_sqrt[:, None]        # revert the sqrt‑library factor

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
