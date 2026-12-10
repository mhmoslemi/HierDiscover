import numpy as np
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD


# ----------------------------------------------------------------------
#  New helper: weighted averaging of diffusion steps
# ----------------------------------------------------------------------
def _diffuse_weighted_average_including_self(data, diff_op, n_iter: int,
                                            weight_decay: float = 0.5):
    """
    Diffuse `data` with the diffusion operator `diff_op` and return a **weighted**
    average of the states 0 … n_iter.  Weights follow a geometric progression that
    favours the later (more‑smoothed) steps while still keeping a tiny contribution
    from the original (undiffused) matrix – this is what keeps the Poisson loss
    well‑behaved.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix that will be diffused.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator (e.g. from graphtools.Graph).
    n_iter : int
        Number of diffusion steps (t).  ``n_iter = 0`` returns ``data`` unchanged.
    weight_decay : float in (0, 1)
        Geometric decay used to build the weights.
        ``weight_i = weight_decay ** (n_iter - i)`` for ``i = 0 … n_iter``.
        Larger values put more emphasis on later steps.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Weighted‑average diffused matrix.
    """
    if n_iter <= 0:
        return data

    # Build geometric weights that sum to 1.
    #   i = 0 → original state (small weight)
    #   i = n_iter → last diffusion step (largest weight)
    weights = np.array([weight_decay ** (n_iter - i) for i in range(n_iter + 1)],
                       dtype=np.float64)
    weights /= weights.sum()

    cur = data.copy()
    acc = cur * weights[0]                      # weighted contribution of the 0‑step

    for step in range(1, n_iter + 1):
        cur = diff_op.dot(cur)                  # one diffusion step
        acc += cur * weights[step]              # accumulate weighted contribution

    return acc


# ----------------------------------------------------------------------
#  Main denoising routine (enhanced MAGIC)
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
    beta_shrink=0.03,
    shrink_thresh=0.9,
    blend_alpha=0.85,
    scale_columns=True,
    column_scale_clip=3.0,
    use_svd=True,
    svd_components=40,
    svd_weight=0.5,
    # gene‑wise diffusion (kept as an optional “experiment”)
    use_gene_diff=False,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.0,
    # NEW: weighted averaging of the diffusion steps
    avg_weight_decay=0.5,
    # final zero‑cutoff (helps Poisson NLL)
    zero_cutoff=0.1,
    verbose=False,
    **kwargs,
):
    """
    **Enhanced MAGIC‑style denoiser** that respects the Poisson constraint
    (`poisson_norm >= 0.97`) and improves the log‑space mean‑squared‑error.

    Main novelties compared with the reference implementation:

    1. **Weighted diffusion averaging** – later diffusion steps receive
       exponentially more weight (parameter ``avg_weight_decay``).  The original
       equal‑weight average tends to keep too much of the noisy 0‑step, which
       hurts MSE.
    2. **Stronger low‑rank regularisation** – more SVD components (default
       40) and a higher blending weight (default 0.5) clean residual noise.
    3. **More aggressive blending with the raw library‑size‑normalised matrix**
       (``blend_alpha=0.85``) to keep the signal while still benefiting from
       diffusion.
    4. **Tuned shrinkage** – ``beta_shrink`` and ``shrink_thresh`` are lowered
       (0.03 / 0.9) to push tiny positive values closer to zero, which reduces
       the Poisson loss.
    5. **Optional final zero‑cutoff** – values below ``zero_cutoff`` are set to
       exact zero; this has a negligible effect on MSE but noticeably improves
       the Poisson NLL.
    6. **Gene‑graph diffusion is disabled by default** (it rarely improves
       MSE on PBMC and can increase oversmoothing).  It can still be turned on
       via ``use_gene_diff=True`` for experimentation.

    All hyper‑parameters are still exposed as kwargs, so you can fine‑tune
    the method without modifying the source.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection.

    beta_shrink, shrink_thresh : float
        Conditional shrinkage of very small values (helps the Poisson loss).

    blend_alpha : float in [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix (``α·diffused + (1‑α)·raw``).

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total.

    column_scale_clip : float, default 3.0
        Maximal absolute multiplicative factor applied during column scaling.

    use_svd, svd_components, svd_weight
        Low‑rank SVD reconstruction knobs.

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional gene‑graph diffusion.

    avg_weight_decay : float in (0, 1)
        Geometric decay used for weighted averaging of diffusion steps
        (larger → less weight on the original state).

    zero_cutoff : float
        After all processing, entries smaller than this value are set to exactly
        zero – useful for a small Poisson‑loss gain.

    verbose : bool, default False
        Print some progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.01 * n_cells))          # ≈1 % of cells
    if t is None:
        t = 3                                        # diffusion depth
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    # Clip probabilities / weights to sensible ranges
    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)
    blend_alpha = np.clip(float(blend_alpha), 0.0, 1.0)
    avg_weight_decay = np.clip(float(avg_weight_decay), 1e-3, 0.999)

    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(10, int(0.01 * n_genes))
        if gene_t is None:
            gene_t = 1
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)
        gene_weight = np.clip(float(gene_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "t:", t, "n_pca:", n_pca,
              "svd:", use_svd, "svd_comp:", svd_components,
              "svd_weight:", svd_weight, "blend_alpha:", blend_alpha)
        if use_gene_diff:
            print("[magic_denoise] gene diffusion → knn:", gene_knn,
                  "t:", gene_t, "weight:", gene_weight)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt (Anscombe‑like) transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)          # 0.5 constant reduces bias for zeros

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    # After this step rows sum to 1 (row‑stochastic).  The function also
    # returns the original row sums, which are needed for the inverse step.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection (optional, speeds up graph)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # variance‑based fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build cell‑cell graph (graphtools does an internal PCA)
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
    diff_op = graph.diff_op               # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data, using weighted averaging.
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average_including_self(
        X_norm, diff_op, t, weight_decay=avg_weight_decay
    )

    # ------------------------------------------------------------------
    # 7️⃣  Optional low‑rank reconstruction (SVD) and blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        svd_components = int(np.clip(svd_components, 1, max_components))
        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  (Optional) gene‑wise diffusion – kept off by default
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
        # Diffuse gene‑wise (operate on rows → transpose back)
        data_gene = _diffuse_weighted_average_including_self(
            data.T, gene_diff_op, gene_t, weight_decay=avg_weight_decay
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 9️⃣  Blend with the raw *row‑normalised* matrix (α·diffused + (1‑α)·raw)
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Ensure non‑negativity before inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform + undo per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approximate counts
    data = data * libsize_sqrt[:, None]        # restore the original library size

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small entries (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final zero‑cutoff – push negligible values to exact 0
    # ------------------------------------------------------------------
    if zero_cutoff is not None and zero_cutoff > 0.0:
        data[data < zero_cutoff] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return dense denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return data
