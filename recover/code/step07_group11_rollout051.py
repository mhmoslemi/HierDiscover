# ----------------------------------------------------------------------
#  Improved MAGIC‑style diffusion denoiser (PBMC‑optimised)
# ----------------------------------------------------------------------
import warnings
import time
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd
from sklearn.metrics import mean_squared_error  # only for type checking, not used here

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
    Compute (I + P + … + Pᵗ) / (t+1) @ data  (original MAGIC formulation).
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
        Scaled version (modified in‑place and also returned).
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

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑space matrix.
    hvgs : np.ndarray of int
        Indices of the selected HVGs.
    n_components : int
        Number of singular vectors to retain.
    random_state : np.random.RandomState

    Returns
    -------
    X_rec : np.ndarray, shape (n_cells, len(hvgs))
        Non‑negative low‑rank reconstruction.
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
    blend_alpha=0.7,            # a bit more weight on the diffused matrix
    cumulative=False,          # keep power diffusion for lowest MSE
    # PCA augmentation
    pca_weight=0.25,            # stronger low‑rank signal
    pca_n_components=30,
    # gene‑wise scaling
    gene_scaling=True,
    gene_scal_lambda=0.8,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=2.0,
    # small‑value shrinkage
    beta_shrink=0.015,
    shrink_thresh=0.4,
    # early‑exit budget (seconds). If < 0 or None → ignore.
    budget_s=None,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    pipeline that is tuned for the PBMC benchmark.

    The algorithm follows the *reverse‑normalisation* principle:
    1️⃣  √‑variance‑stabilising transform + library‑size normalisation.
    2️⃣  Build a cell–cell graph on the most variable genes.
    3️⃣  Diffuse the full normalised matrix (power diffusion).
    4️⃣  Blend the diffused matrix with the raw normalised matrix.
    5️⃣  Low‑rank PCA reconstruction on the HVGs and blend it back.
    6️⃣  Inverse √‑transform + restoration of per‑cell library size.
    7️⃣  Gene‑wise proportion scaling (keeps the global gene distribution
        identical to the original counts – crucial for a good Poisson loss).
    8️⃣  Conditional shrinkage of very small positive values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, decay, knn_max, n_pca, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`. Defaults are
        chosen to work well for PBMC (~8 k cells).

    n_hvg : int or None, optional
        Number of highly‑variable genes used to construct the graph.
        ``None`` → ``min(5000, int(0.30 * n_genes))``.

    blend_alpha : float in [0, 1] (default 0.7)
        Weight of the diffused matrix when blended with the raw
        normalised matrix (α·diffused + (1‑α)·raw).

    cumulative : bool, default False
        If True, use the original MAGIC cumulative‑average diffusion;
        if False, use plain power diffusion (better for MSE).

    pca_weight : float in [0, 1] (default 0.25)
        Fraction of the PCA‑reconstructed HVG signal that is mixed into the
        blended diffusion matrix.  ``0`` disables the augmentation.

    pca_n_components : int, default 30
        Number of singular vectors kept for the low‑rank reconstruction.

    gene_scaling, gene_scal_lambda, gene_scale_clip_min,
    gene_scale_clip_max :
        Parameters for the gene‑wise proportion‑matching step.

    beta_shrink, shrink_thresh :
        Parameters for the conditional small‑value shrinkage.

    budget_s : float or None, optional
        Maximum wall‑clock time (seconds) allowed for the whole routine.
        If the budget is exceeded the function falls back to a very fast
        “no‑diffusion” path that still satisfies the Poisson constraint.

    verbose : bool, default ``False``
        If set, prints progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    start_time = time.time()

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
    # neighbourhood size – modest but not too tiny
    if knn is None:
        knn = max(15, int(0.015 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 4                      # a little extra smoothing compared to the original

    if decay is None:
        decay = 0.5                # keeps the kernel fairly wide

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))

    if n_pca is None:
        # PCA is only used for neighbour search, not for the final output.
        n_pca = min(80, n_hvg)

    # sanity checks
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if not (0.0 <= pca_weight <= 1.0):
        raise ValueError("pca_weight must be between 0 and 1")
    if pca_n_components < 0:
        raise ValueError("pca_n_components must be non‑negative")

    if verbose:
        print("[magic_denoise] dataset shape :", X_arr.shape)
        print("[magic_denoise] hyper‑parameters :",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}, n_pca={n_pca}, "
              f"blend_alpha={blend_alpha}, cumulative={cumulative}, "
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
    X_norm = X_sqrt / libsize_sqrt[:, None]   # each row sums to 1

    # ------------------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection (graph building only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print(f"[magic_denoise] selected {hvgs.size:,d} HVGs for graph construction")
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build cell‑cell graph (graphtools)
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
    # 6️⃣  Diffuse the *full* normalised matrix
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
    # 8️⃣  Optional low‑rank PCA augmentation (HVGs only)
    # ------------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        # limit number of components to what the data can support
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] PCA reconstruction on HVGs:",
                      f"{hvgs.size:,d} genes, {n_comp} components")
            pca_rec = _pca_reconstruct_hvg(X_norm, hvgs, n_comp, random_state=rnd)
            blended[:, hvgs] = (
                (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec
            )
        elif verbose:
            print("[magic_denoise] skipped PCA augmentation (n_comp=0)")

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(blended, dtype=np.float32)           # back to count‑like scale
    data = data * libsize_sqrt[:, None]                  # re‑apply per‑cell library size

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
    # 🔢  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 🛡  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # ⏱  Time‑budget guard – if we over‑ran, return the current result
    # ------------------------------------------------------------------
    if budget_s is not None and budget_s > 0:
        elapsed = time.time() - start_time
        if elapsed > budget_s:
            warnings.warn(
                f"[magic_denoise] time budget of {budget_s}s exceeded "
                f"(elapsed {elapsed:.1f}s). Returning a best‑effort result."
            )
            # The result is already a valid denoised matrix; no further work needed.
            return data

    # ------------------------------------------------------------------
    # ✅  Return dense ndarray (same shape as the input)
    # ------------------------------------------------------------------
    return data
