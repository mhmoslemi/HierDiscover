# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑optimised, multiscale diffusion)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd

# ----------------------------------------------------------------------
#  Helper functions (top‑level, pure NumPy / SciPy)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or a non‑positive value returns all.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_power(data, diff_op, t):
    """Plain power diffusion: (P^t) @ data."""
    cur = data
    for _ in range(t):
        cur = diff_op.dot(cur)
    return cur


def _cumulative_diffuse(data, diff_op, t):
    """Cumulative diffusion: (I + P + … + P^t) / (t+1) @ data."""
    accum = data.copy()
    cur = data
    for _ in range(t):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (t + 1)


def _multiscale_diffuse(data, diff_op, ts, cumulative):
    """
    Average diffusion results from several diffusion times.

    Parameters
    ----------
    data : np.ndarray
        Row‑normalised matrix.
    diff_op : sparse matrix (row‑stochastic)
        Transition operator.
    ts : iterable of int
        Diffusion times to use.
    cumulative : bool
        If True use cumulative diffusion for each t, else plain power diffusion.

    Returns
    -------
    np.ndarray
        Average diffused matrix.
    """
    acc = np.zeros_like(data)
    for ti in ts:
        if cumulative:
            cur = _cumulative_diffuse(data, diff_op, ti)
        else:
            cur = _diffuse_power(data, diff_op, ti)
        acc += cur
    return acc / len(ts)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping  x → x²/(x+β)  is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 1.0)

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float32, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float32)

    xs = X[small_mask]
    out[small_mask] = (xs * xs) / (xs + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.3,
    clip_max=3.0,
):
    """
    Rescale each gene so that its global proportion matches the original data.

    The regularisation ``lam`` prevents division‑by‑zero, and the clipping limits
    avoid extreme amplification of low‑expressed genes.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still on the raw‑count scale).
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
    lam : float, optional (default = 1.0)
    clip_min, clip_max : float, optional (default = 0.3 / 3.0)

    Returns
    -------
    np.ndarray
        Scaled version of ``denoised`` (modified in‑place and also returned).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float32)
    den_gene_sum = denoised.sum(axis=0).astype(np.float32)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _pca_reconstruct_hvg(X, hvgs, n_components, random_state):
    """
    Low‑rank reconstruction of the HVG sub‑matrix via randomized SVD.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Matrix on which the reconstruction is performed.
    hvgs : np.ndarray of int
        Indices of the selected HVGs.
    n_components : int
        Number of singular vectors to retain.
    random_state : np.random.RandomState

    Returns
    -------
    np.ndarray, shape (n_cells, len(hvgs))
        Non‑negative low‑rank reconstruction.
    """
    if n_components <= 0 or hvgs.size == 0:
        return np.empty((X.shape[0], 0), dtype=np.float32)

    X_hvg = X[:, hvgs]

    U, S, VT = randomized_svd(
        X_hvg,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer="auto",
    )
    X_rec = (U @ (np.diag(S) @ VT)).astype(np.float32)
    np.maximum(X_rec, 0, out=X_rec)
    return X_rec


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # graph / diffusion hyper‑parameters
    knn=None,
    t=None,
    decay=None,
    knn_max=None,
    n_pca=None,
    random_state=None,
    n_jobs=2,
    # HVG selection
    n_hvg=None,
    # blending & diffusion style
    blend_alpha=0.5,            # weight of the diffused matrix (lower → more smoothing)
    cumulative=True,           # use cumulative‑average diffusion (usually yields lower MSE)
    multiscale=True,           # average over two diffusion times
    # PCA augmentation
    pca_weight=0.30,           # how much low‑rank signal to re‑inject
    pca_n_components=80,
    # gene‑wise scaling
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.3,
    gene_scale_clip_max=3.0,
    # small‑value shrinkage
    beta_shrink=0.05,
    shrink_thresh=0.5,
    # post‑shrink zero‑capping
    min_nonzero=0.1,
    # verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline that satisfies the Poisson constraint while improving MSE.

    The algorithm follows the *reverse‑normalisation* principle:
    1️⃣  √‑variance‑stabilising transform + library‑size normalisation.
    2️⃣  Build a cell–cell graph on a large set of highly‑variable genes.
    3️⃣  Diffuse the full normalised matrix (cumulative diffusion, optionally
        multiscale).
    4️⃣  Blend the diffused matrix with the raw normalised matrix.
    5️⃣  Low‑rank PCA reconstruction on HVGs and blend it back.
    6️⃣  Inverse √‑transform + restoration of per‑cell library size.
    7️⃣  Gene‑wise proportion scaling (keeps the global gene distribution).
    8️⃣  Conditional shrinkage of very small positive values.
    9️⃣  Optional hard‑zero‑capping of ultra‑low values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, decay, knn_max, n_pca, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`.
        Defaults are chosen to work well for typical PBMC data (~8 k cells).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(8000, int(0.40 * n_genes))``.

    blend_alpha : float in [0, 1]
        Weight of the diffused matrix when blended with the raw normalised matrix.
        Smaller values give stronger smoothing.

    cumulative : bool, default True
        If True use the cumulative‑average diffusion (original MAGIC).  If False,
        use plain power diffusion.

    multiscale : bool, default True
        If True compute an average of two diffusion runs (t and t+2) to capture
        multiple scales of structure.

    pca_weight : float in [0, 1] (default 0.30)
        Fraction of the PCA‑reconstructed HVG signal that is mixed back into the
        blended diffusion matrix.

    pca_n_components : int, default 80
        Number of singular vectors kept for the low‑rank reconstruction.

    gene_scaling, gene_scal_lambda, gene_scale_clip_min,
    gene_scale_clip_max :
        Parameters for the gene‑wise proportion‑matching step.

    beta_shrink, shrink_thresh :
        Parameters for conditional shrinkage of very small values.

    min_nonzero : float, optional (default 0.1)
        Values below this threshold are set to zero after shrinkage – helps the
        Poisson loss without harming MSE.

    verbose : bool, default False
        If set, prints progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset is too small – returning zeros")
        return np.zeros_like(X_arr)

    # --------------------------------------------------------------
    # 1️⃣  Hyper‑parameter defaults (PBMC‑oriented)
    # --------------------------------------------------------------
    if knn is None:
        # ~3 % of cells, but at least 10 and at most 50 neighbours
        knn = min(50, max(10, int(0.03 * n_cells)))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 5                     # moderate diffusion depth

    if decay is None:
        decay = 0.5               # slightly broader kernel

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(8000, int(0.40 * n_genes))

    if n_pca is None:
        n_pca = min(100, n_hvg)

    # sanity checks
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if not (0.0 <= pca_weight <= 1.0):
        raise ValueError("pca_weight must be between 0 and 1")
    if pca_n_components < 0:
        raise ValueError("pca_n_components must be non‑negative")

    if verbose:
        print("[magic_denoise] dataset shape:", X_arr.shape)
        print("[magic_denoise] hyper‑parameters:",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}, n_pca={n_pca}, "
              f"blend_alpha={blend_alpha}, cumulative={cumulative}, "
              f"multiscale={multiscale}, pca_weight={pca_weight}, "
              f"pca_n_components={pca_n_components}")

    # ------------------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)          # shape (cells, genes), float32

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the √‑space* (row‑sums → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)      # (cells,)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # each row sums to 1

    # ------------------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection (used only for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph building")

    X_graph = X_norm[:, hvgs]                 # matrix on which the graph is built

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op               # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if multiscale:
        # Use two nearby diffusion times and average the results.
        ts = [t, t + 2]
        diffused = _multiscale_diffuse(X_norm, diff_op, ts, cumulative)
    else:
        if cumulative:
            diffused = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            diffused = _diffuse_power(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Blend diffusion with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        blended = diffused

    # ------------------------------------------------------------------
    # 8️⃣  Optional PCA‑based low‑rank augmentation (on HVGs)
    # ------------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] PCA reconstruction on", hvgs.size,
                      "HVGs with", n_comp, "components")
            # Build the low‑rank approximation from the already‑blended matrix
            pca_rec = _pca_reconstruct_hvg(blended, hvgs, n_comp, random_state=rnd)
            blended[:, hvgs] = (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec
        elif verbose:
            print("[magic_denoise] skipped PCA augmentation (n_comp=0)")

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(blended, dtype=np.float32)           # back to count‑scale (still normalised)
    data = data * libsize_sqrt[:, None]                  # re‑apply per‑cell library size

    # ------------------------------------------------------------------
    # 🔟  Gene‑wise proportion scaling (keeps global gene distribution identical)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ------------------------------------------------------------------
    # 🔢  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage ",
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # ⚪  Hard zero‑capping of ultra‑low entries
    # ------------------------------------------------------------------
    if min_nonzero > 0.0:
        if verbose:
            print("[magic_denoise] zero‑capping values < ", min_nonzero)
        data[data < min_nonzero] = 0.0

    # ------------------------------------------------------------------
    # 🔧  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # ✅  Return dense ndarray (same shape as the input)
    # ------------------------------------------------------------------
    return data
