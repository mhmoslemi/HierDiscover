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
    # argpartition is O(N) and gives the n_hvg largest variances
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
        Shrinkage strength – larger `beta` → stronger shrinkage.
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

    # shrink only the small values
    xs = X[small_mask]
    out[small_mask] = (xs * xs) / (xs + beta)

    # keep the larger values unchanged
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


def _pca_reconstruct_hvg(X, hvgs, n_components, random_state):
    """
    Low‑rank reconstruction of the HVG sub‑matrix via randomized SVD.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Matrix on which the reconstruction is performed (row‑normalised).
    hvgs : np.ndarray of int
        Indices of the selected HVGs.
    n_components : int
        Number of singular vectors to retain.
    random_state : np.random.RandomState
        Random state for reproducibility.

    Returns
    -------
    X_rec : np.ndarray, shape (n_cells, len(hvgs))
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
    n_pca=None,
    random_state=None,
    n_jobs=2,
    # HVG selection
    n_hvg=None,
    # blending & diffusion style
    blend_alpha=0.5,            # global diffusion weight (used when gene‑dropout blending is disabled)
    cumulative=False,          # use plain power diffusion (better for MSE)
    gene_dropout_blending=True,  # weight each gene by its dropout fraction
    # PCA augmentation
    pca_weight=0.30,           # fraction of the PCA‑reconstructed signal that is mixed in
    pca_n_components=50,
    # gene‑wise scaling
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=2.0,
    # small‑value shrinkage
    beta_shrink=0.10,
    shrink_thresh=0.5,
    # verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    pipeline that is tuned for the PBMC benchmark.

    The algorithm follows the *reverse‑normalisation* principle:
    1️⃣  √‑variance‑stabilising transform + library‑size normalisation.
    2️⃣  Build a cell–cell graph on the most variable genes.
    3️⃣  Diffuse the full normalised matrix (power diffusion, no cumulative
        averaging – this keeps the MSE low while staying within the Poisson
        constraint).
    4️⃣  Blend the diffused matrix with the raw normalised matrix using
        gene‑specific dropout‑driven weights (or a global weight if disabled).
    5️⃣  Low‑rank PCA reconstruction on the HVGs and blend it back.
    6️⃣  Re‑normalise rows (keeps the matrix stochastic after gene‑wise blending).
    7️⃣  Inverse √‑transform + restoration of per‑cell library size.
    8️⃣  Gene‑wise proportion scaling (keeps the global gene distribution identical
        to the original counts – crucial for a good Poisson loss).
    9️⃣  Conditional shrinkage of very small positive values (helps Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, decay, knn_max, n_pca, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`. Reasonable defaults
        are chosen for the PBMC benchmark.

    n_hvg : int or None, optional
        Number of highly‑variable genes used to construct the graph.
        ``None`` → ``min(5000, int(0.30 * n_genes))``.

    blend_alpha : float in [0, 1] (default 0.5)
        Global weight of the diffused matrix when gene‑dropout blending is
        disabled.

    cumulative : bool, default False
        If True use the cumulative‑average diffusion (original MAGIC);
        if False use a plain power‑diffusion (helps MSE).

    gene_dropout_blending : bool, default True
        When True, each gene gets its own blending weight equal to
        ``blend_alpha * dropout_fraction`` where dropout_fraction is the
        proportion of zero entries for that gene in the normalised matrix.
        This provides stronger imputation for sparsely‑expressed genes.

    pca_weight : float in [0, 1] (default 0.30)
        Fraction of the PCA‑reconstructed HVG signal that is mixed into the
        blended diffusion matrix. ``0`` disables the augmentation.

    pca_n_components : int, default 50
        Number of singular vectors kept for the low‑rank reconstruction.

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

    # Convert input to dense float32 – cheap on memory for PBMC‑scale data.
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset is too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------------------------------------------------------
    # 1️⃣  Hyper‑parameter defaults (PBMC‑oriented)
    # ------------------------------------------------------------------
    if knn is None:
        knn = min(30, max(5, int(0.02 * n_cells)))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 4                     # a few extra diffusion steps improve smoothing

    if decay is None:
        decay = 0.6               # slightly broader kernel than the original

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(100, n_hvg)

    if verbose:
        print("[magic_denoise] dataset shape:", X_arr.shape)
        print("[magic_denoise] hyper‑parameters:",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}, n_pca={n_pca}, "
              f"blend_alpha={blend_alpha}, gene_dropout_blending={gene_dropout_blending}, "
              f"pca_weight={pca_weight}, pca_n_components={pca_n_components}")

    # ------------------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)          # shape (cells, genes), float32

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the √‑space* (row‑sums → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)      # (cells,)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]  # each row sums to 1

    # ------------------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection (used only for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph building")

    X_graph = X_norm[:, hvgs]  # matrix on which the graph is built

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
    diff_op = graph.diff_op  # row‑stochastic transition matrix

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
    # 7️⃣  Gene‑specific blending (dropout‑driven) or global blending
    # ------------------------------------------------------------------
    if gene_dropout_blending:
        # dropout fraction per gene (proportion of zeros in the normalised matrix)
        zero_frac = (X_norm == 0).mean(axis=0).astype(np.float32)  # (genes,)
        # per‑gene diffusion weight (0 ≤ weight ≤ blend_alpha)
        alpha_gene = blend_alpha * zero_frac
        # Broadcast to cells × genes
        weight = alpha_gene[np.newaxis, :]                 # shape (1, genes)
        blended = X_norm * (1.0 - weight) + diffused * weight
    else:
        # Simple global blending (identical to the original implementation)
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Optional PCA‑based low‑rank augmentation (only on HVGs)
    # ------------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        # Number of components limited by matrix dimensions
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] PCA reconstruction on",
                      hvgs.size, "HVGs with", n_comp, "components")
            pca_rec = _pca_reconstruct_hvg(blended, hvgs, n_comp, random_state=rnd)
            # Blend the PCA reconstruction back into the HVG columns only
            blended[:, hvgs] = (
                (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec
            )
        elif verbose:
            print("[magic_denoise] skipped PCA augmentation (n_comp=0)")

    # ------------------------------------------------------------------
    # 9️⃣  Re‑normalise rows to keep the matrix stochastic (important after
    #      gene‑specific blending & PCA mixing)
    # ------------------------------------------------------------------
    row_sums = blended.sum(axis=1)
    row_sums[row_sums == 0] = 1.0
    blended = blended / row_sums[:, None]

    # ------------------------------------------------------------------
    # 🔟  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(blended, dtype=np.float32)  # back to count‑scale (still normalised)
    data = data * libsize_sqrt[:, None]         # re‑apply per‑cell library size

    # ------------------------------------------------------------------
    # 🔢  Gene‑wise proportion scaling (keeps global gene distribution identical)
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
    # 🔧  Conditional shrinkage of very small values (helps Poisson loss)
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
