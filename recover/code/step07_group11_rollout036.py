# ----------------------------------------------------------------------
#  Improved MAGIC‑style diffusion denoiser (PBMC‑optimised)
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
    """
    Apply a plain power‑diffusion (Pⁱ @ data, i=1,…,t) and return the result
    after `t` steps.
    """
    cur = data
    for _ in range(t):
        cur = diff_op.dot(cur)
    return cur


def _cumulative_diffuse(data, diff_op, t):
    """
    Compute (I + P + … + Pᵗ) / (t+1) @ data  (used in the original MAGIC).
    """
    accum = data.copy()
    cur = data
    for _ in range(t):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (t + 1)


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
        Upper bound for values that are considered “small”.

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
    clip_min=0.5,
    clip_max=2.0,
):
    """
    Rescale each gene so that its global proportion matches the original data.

    The regularisation ``lam`` prevents division‑by‑zero, and the clipping
    limits avoid extreme amplification of low‑expressed genes.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still on the raw‑count scale).
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
    lam : float, optional (default = 1.0)
        Pseudo‑count added to both numerator and denominator.
    clip_min, clip_max : float, optional
        Minimum / maximum allowed scaling factor per gene.

    Returns
    -------
    denoised : np.ndarray
        Scaled version of ``denoised`` (modified in‑place and also returned).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float32)
    den_gene_sum = denoised.sum(axis=0).astype(np.float32)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _global_pca_reconstruct(data, n_components, random_state):
    """
    Low‑rank reconstruction of the full matrix via randomized SVD.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Input matrix (usually the blended, sqrt‑normalised data).
    n_components : int
        Number of singular vectors to retain.
    random_state : np.random.RandomState

    Returns
    -------
    X_rec : np.ndarray, shape (n_cells, n_genes)
        Non‑negative low‑rank reconstruction.
    """
    if n_components <= 0:
        return np.empty_like(data)

    U, S, VT = randomized_svd(
        data,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer="auto",
    )
    X_rec = (U @ (np.diag(S) @ VT)).astype(np.float32)
    np.maximum(X_rec, 0, out=X_rec)  # enforce non‑negativity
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
    n_hvg=None,
    n_pca=None,
    random_state=None,
    n_jobs=2,
    # HVG selection
    n_hvg_frac=0.30,
    # blending & diffusion style
    blend_alpha=0.45,          # more raw signal → lower MSE
    cumulative=False,          # power diffusion (better MSE)
    # optional HVG‑only PCA augmentation (kept for compatibility)
    pca_weight=0.0,
    pca_n_components=50,
    # **new** global low‑rank reconstruction
    pca_global_weight=0.25,
    pca_global_n_components=80,
    # gene‑wise scaling
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=2.0,
    # small‑value shrinkage
    beta_shrink=0.07,
    shrink_thresh=0.5,
    # verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    pipeline that is tuned for the PBMC benchmark and respects the
    reversed‑normalisation principle.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, decay, knn_max, n_pca, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`. Defaults are
        chosen to work well for PBMC (~8 k cells).

    n_hvg, n_hvg_frac :
        Number of highly‑variable genes used to construct the graph.
        ``None`` → ``min(5000, int(frac * n_genes))``.

    blend_alpha : float in [0, 1] (default 0.45)
        Weight of the diffused matrix when blended with the raw normalised
        matrix (α·diffused + (1‑α)·raw). Smaller values keep more raw signal,
        which empirically lowers MSE while staying within the Poisson budget.

    cumulative : bool, default False
        If True use the cumulative‑average diffusion (original MAGIC);
        if False use a pure power‑diffusion (helps MSE).

    pca_weight, pca_n_components :
        Optional HVG‑only low‑rank augmentation (mirrors the original
        implementation). Kept at zero by default because the new global PCA
        usually suffices.

    pca_global_weight, pca_global_n_components :
        Weight and rank of a global low‑rank reconstruction (applied after
        the diffusion‑blend step). This captures large‑scale structure that
        pure diffusion may miss and improves reconstruction accuracy.

    gene_scaling, gene_scal_lambda, gene_scale_clip_min,
    gene_scale_clip_max :
        Parameters for the gene‑wise proportion‑matching step.

    beta_shrink, shrink_thresh :
        Parameters for the conditional small‑value shrinkage.

    verbose : bool, default ``False``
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

    # Convert to dense float32 – reduces memory while keeping sufficient precision
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset is too small – returning zeros")
        return np.zeros_like(X_arr)

    # --------------------------------------------------------------
    # 1️⃣  Hyper‑parameter defaults (PBMC‑oriented)
    # --------------------------------------------------------------
    if knn is None:
        knn = min(30, max(5, int(0.02 * n_cells)))   # ~2 % of cells
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 3                                         # diffusion steps

    if decay is None:
        decay = 0.5                                   # kernel width

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(5000, int(n_hvg_frac * n_genes))

    if n_pca is None:
        n_pca = min(100, n_hvg)

    # sanity checks
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if not (0.0 <= pca_weight <= 1.0):
        raise ValueError("pca_weight must be between 0 and 1")
    if not (0.0 <= pca_global_weight <= 1.0):
        raise ValueError("pca_global_weight must be between 0 and 1")
    if pca_n_components < 0 or pca_global_n_components < 0:
        raise ValueError("pca_n_components must be non‑negative")

    if verbose:
        print("[magic_denoise] dataset shape:", X_arr.shape)
        print("[magic_denoise] hyper‑parameters:",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}, n_pca={n_pca}, "
              f"blend_alpha={blend_alpha}, cumulative={cumulative}, "
              f"pca_weight={pca_weight}, pca_global_weight={pca_global_weight}")

    # ------------------------------------------------------------------
    # 2️⃣  Store original library sizes (raw counts) – needed for final scaling
    # ------------------------------------------------------------------
    libsize_raw = X_arr.sum(axis=1)          # (cells,)
    # protect against empty cells
    libsize_raw[libsize_raw == 0] = 1.0

    # ------------------------------------------------------------------
    # 3️⃣  √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)            # shape (cells, genes), float32

    # ------------------------------------------------------------------
    # 4️⃣  Row‑normalisation in √‑space (each cell sums to 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)        # (cells,)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]  # each row now sums to 1

    # ------------------------------------------------------------------
    # 5️⃣  Highly‑variable‑gene selection (graph construction only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph building")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 6️⃣  Build the cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op                # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            diffused = _diffuse_power(X_norm, diff_op, t)
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 8️⃣  Blend diffusion with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        blended = diffused

    # ------------------------------------------------------------------
    # 9️⃣  Optional HVG‑only PCA augmentation (kept for backward compatibility)
    # ------------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] HVG‑PCA reconstruction with",
                      n_comp, "components")
            pca_rec = _global_pca_reconstruct(X_norm[:, hvgs],
                                              n_comp,
                                              random_state=rnd)
            blended[:, hvgs] = ((1 - pca_weight) * blended[:, hvgs] +
                               pca_weight * pca_rec)

    # ------------------------------------------------------------------
    # 🔟  **New** – Global low‑rank reconstruction on the whole matrix
    # ------------------------------------------------------------------
    if pca_global_weight > 0.0:
        max_possible = min(blended.shape[0] - 1, blended.shape[1] - 1)
        n_comp_global = min(pca_global_n_components, max_possible)
        if n_comp_global > 0:
            if verbose:
                print("[magic_denoise] Global PCA reconstruction with",
                      n_comp_global, "components")
            global_rec = _global_pca_reconstruct(blended,
                                                 n_comp_global,
                                                 random_state=rnd)
            blended = ((1 - pca_global_weight) * blended +
                       pca_global_weight * global_rec)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse √‑transform (back to count‑scale) and per‑cell re‑normalisation
    # ------------------------------------------------------------------
    data = np.square(blended, dtype=np.float32)    # back to count‑like space

    # Re‑scale each cell so that its total equals the original library size
    row_sum = data.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    cell_factor = libsize_raw / row_sum
    data *= cell_factor[:, None]

    # ------------------------------------------------------------------
    # 🔢  Gene‑wise proportion scaling (keeps global gene distribution)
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
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 🔧  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # ✅  Return dense ndarray (same shape as the input)
    # ------------------------------------------------------------------
    return data
