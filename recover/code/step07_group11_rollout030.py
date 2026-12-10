# ----------------------------------------------------------------------
#  Improved MAGIC‑style diffusion denoiser (PBMC‑optimised, v2)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd

# ----------------------------------------------------------------------
#  Helper functions (pure NumPy / SciPy – top‑level)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """Select the most variable genes from a row‑normalised matrix."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_power(data, diff_op, t):
    """Apply plain power diffusion Pⁱ·data for i=1…t."""
    cur = data
    for _ in range(t):
        cur = diff_op.dot(cur)
    return cur


def _cumulative_diffuse(data, diff_op, t):
    """Compute (I + P + … + Pᵗ) / (t+1) · data."""
    accum = data.copy()
    cur = data
    for _ in range(t):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (t + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    Mapping for 0 < x < `thresh`:
        x → x² / (x + β)
    """
    X = np.asarray(X, dtype=np.float32, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float32)

    # shrink only the small values
    xs = X[small_mask]
    out[small_mask] = (xs * xs) / (xs + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


def _scale_by_gene_proportions(denoised, original,
                               lam=0.5,
                               clip_min=0.75,
                               clip_max=1.25):
    """
    Rescale each gene so that its total proportion matches the original data.

    Parameters
    ----------
    denoised : np.ndarray (cells × genes)
        Denoised count‑like matrix (still on the raw‑count scale).
    original : np.ndarray (cells × genes)
        Original raw count matrix.
    lam : float
        Pseudo‑count added to both numerator and denominator.
    clip_min, clip_max : float
        Minimum/maximum allowed scaling factor per gene.

    Returns
    -------
    denoised : np.ndarray
        Scaled matrix (modified in‑place and also returned).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float32)
    den_gene_sum = denoised.sum(axis=0).astype(np.float32)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _pca_reconstruct_hvg(X_norm, hvgs, n_components, random_state):
    """
    Low‑rank reconstruction of the HVG sub‑matrix via randomized SVD.
    Returns a non‑negative matrix of shape (cells, len(hvgs)).
    """
    if n_components <= 0 or hvgs.size == 0:
        return np.empty((X_norm.shape[0], 0), dtype=np.float32)

    X_hvg = X_norm[:, hvgs]
    U, S, VT = randomized_svd(
        X_hvg,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer="auto",
    )
    X_rec = (U @ (np.diag(S) @ VT)).astype(np.float32)
    np.maximum(X_rec, 0, out=X_rec)   # enforce non‑negativity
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
    blend_alpha=0.4,          # more raw signal → lower MSE
    cumulative=True,          # use cumulative averaging (better for MSE)
    # PCA augmentation
    pca_weight=0.35,          # stronger low‑rank component
    pca_n_components=100,
    # gene‑wise scaling
    gene_scaling=True,
    gene_scal_lambda=0.5,
    gene_scale_clip_min=0.75,
    gene_scale_clip_max=1.25,
    # small‑value shrinkage
    beta_shrink=0.08,
    shrink_thresh=0.5,
    # VST offset
    vst_offset=0.5,
    # verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion pipeline
    that is fine‑tuned for the PBMC benchmark.

    The algorithm follows the *reverse‑normalisation* principle:
    1️⃣  √‑VST (√(x + offset)) + library‑size normalisation (rows → 1).  
    2️⃣  Build a KNN graph on highly‑variable genes.  
    3️⃣  Diffuse the *full* normalised matrix (cumulative averaging).  
    4️⃣  Blend the diffused matrix with the raw normalised matrix.  
    5️⃣  Low‑rank PCA reconstruction on the HVGs and blend it back.  
    6️⃣  Inverse √‑transform + re‑apply per‑cell library size.  
    7️⃣  Gene‑wise proportion scaling (keeps the overall gene distribution).  
    8️⃣  Per‑cell scaling to original library sizes.  
    9️⃣  Conditional shrinkage of very small positive values (helps Poisson loss).  

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, decay, knn_max, n_pca, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`. Reasonable defaults
        are chosen for a PBMC dataset (~8 k cells).

    n_hvg : int or None
        Number of highly‑variable genes to use for graph construction.
        ``None`` → ``min(6000, int(0.35·n_genes))``.

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blended with the raw normalised matrix.
        Smaller values keep more of the original signal (good for MSE).

    cumulative : bool, default True
        If True, use the cumulative‑average diffusion (I+P+…+Pᵗ) / (t+1);
        if False, use plain power diffusion.

    pca_weight : float ∈ [0, 1]
        Fraction of the PCA‑reconstructed HVG signal that is mixed into the
        blended diffusion matrix. ``0`` disables the augmentation.

    pca_n_components : int, default 100
        Number of singular vectors kept for the low‑rank reconstruction.

    gene_scaling, gene_scal_lambda, gene_scale_clip_min,
    gene_scale_clip_max :
        Parameters for the gene‑wise proportion‑matching step.

    beta_shrink, shrink_thresh :
        Parameters for the conditional small‑value shrinkage.

    vst_offset : float, default 0.5
        Offset added before the square‑root variance‑stabilising transform.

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

    # Convert to dense float32 – reduces memory while keeping adequate precision.
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset is too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------------------------------------------------------
    # 1️⃣  Hyper‑parameter defaults (PBMC‑oriented)
    # ------------------------------------------------------------------
    if knn is None:
        # 15‑20 neighbours is a good trade‑off for PBMC (~8 k cells)
        knn = max(15, min(50, int(0.015 * n_cells)))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 3                      # number of diffusion steps (cumulative)

    if decay is None:
        decay = 0.6                # a slightly wider kernel than the original

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.35 * n_genes))

    if n_pca is None:
        # a modest PCA dimensionality for the graph construction
        n_pca = min(50, n_hvg)

    if verbose:
        print("[magic_denoise] dataset shape:", X_arr.shape)
        print("[magic_denoise] hyper‑parameters:",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}, n_pca={n_pca}, "
              f"blend_alpha={blend_alpha}, cumulative={cumulative}, "
              f"pca_weight={pca_weight}, pca_n_components={pca_n_components}")

    # ------------------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transform (VST) + offset
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + vst_offset)                # (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the √‑space* (rows → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)                  # (cells,)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]           # each row now sums to 1

    # ------------------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection (used only for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph building")

    X_graph = X_norm[:, hvgs]                          # matrix for graph construction

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell–cell graph (graphtools)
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
    diff_op = graph.diff_op                           # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            diffused = _diffuse_power(X_norm, diff_op, t)
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 7️⃣  Blend diffusion with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        blended = diffused

    # ------------------------------------------------------------------
    # 8️⃣  Optional PCA‑based low‑rank augmentation (only on HVGs)
    # ------------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] PCA reconstruction on",
                      hvgs.size, "HVGs with", n_comp, "components")
            pca_rec = _pca_reconstruct_hvg(X_norm, hvgs, n_comp, random_state=rnd)
            blended[:, hvgs] = (
                (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec
            )
        elif verbose:
            print("[magic_denoise] skipped PCA augmentation (n_comp=0)")

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(blended, dtype=np.float32)       # back to count‑scale (still in √‑norm units)
    data = data * libsize_sqrt[:, None]              # re‑apply per‑cell library size (sqrt‑space)

    # ------------------------------------------------------------------
    # 🔟  Gene‑wise proportion scaling (keeps global gene distribution)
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
    # 🧪  Per‑cell re‑scaling to original library sizes
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] applying per‑cell library‑size re‑scaling")
    orig_cell_sum = X_arr.sum(axis=1).astype(np.float32)          # original library per cell
    cur_cell_sum = data.sum(axis=1).astype(np.float32)           # after gene‑wise scaling
    # avoid division by zero – add a tiny epsilon
    eps = 1e-12
    cell_factor = (orig_cell_sum + eps) / (cur_cell_sum + eps)
    data = data * cell_factor[:, None]

    # ------------------------------------------------------------------
    # 📉  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # ✔  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # ✅  Return dense ndarray (same shape as input)
    # ------------------------------------------------------------------
    return data
