# ----------------------------------------------------------------------
#  Improved MAGIC‑style diffusion denoiser (PBMC‑optimised)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd

# ----------------------------------------------------------------------
#  Helper functions (all top‑level)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, low_mean_percentile=5):
    """
    Select highly‑variable genes using a simple dispersion score (var/mean)
    after discarding the lowest‑expressed genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑space expression matrix.
    n_hvg : int
        Number of genes to keep.
    low_mean_percentile : float, optional (default = 5)
        Genes whose mean expression falls below this percentile are ignored
        before ranking by dispersion.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the chosen genes.
    """
    n_genes = X_norm.shape[1]
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    # mean / variance per gene in √‑space
    mean = X_norm.mean(axis=0)
    var = X_norm.var(axis=0)

    # filter out the very low‑mean genes (they are mostly noise)
    thresh = np.percentile(mean, low_mean_percentile)
    valid_mask = mean >= thresh
    if not np.any(valid_mask):
        valid_mask = np.arange(n_genes)  # fallback – use all genes
    else:
        valid_mask = np.where(valid_mask)[0]

    # dispersion = variance / mean (add epsilon for safety)
    dispersion = var[valid_mask] / (mean[valid_mask] + 1e-12)

    # pick top‑n_hvg by dispersion
    if n_hvg >= valid_mask.size:
        return valid_mask
    top_idx = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return valid_mask[top_idx]


def _diffuse_once(data, diff_op):
    """One diffusion step: multiply by the transition matrix."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the cumulative‑average diffusion:
        (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Soft‑compress values 0 < x < `thresh` by the mapping
        x → x² / (x + β)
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
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink the small positive entries
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.5,
    clip_max=3.0,
):
    """
    Rescale each gene so that its total sum matches the original sum.

    The regularisation ``lam`` prevents division‑by‑zero and the clipping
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
        Scaled version (modified in‑place and also returned).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _pca_reconstruct_hvg(X_norm, hvgs, n_components, random_state):
    """
    Low‑rank reconstruction of the HVG matrix using truncated SVD.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised √‑space matrix.
    hvgs : np.ndarray of int
        Column indices of the selected HVGs.
    n_components : int
        Number of singular vectors to retain.
    random_state : np.random.RandomState

    Returns
    -------
    X_rec : np.ndarray, shape (n_cells, len(hvgs))
        Non‑negative low‑rank reconstruction of the HVG sub‑matrix.
    """
    if n_components <= 0 or hvgs.size == 0:
        return np.empty((X_norm.shape[0], 0), dtype=np.float64)

    X_hvg = X_norm[:, hvgs]

    U, S, VT = randomized_svd(
        X_hvg,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer="auto",
    )
    X_rec = np.dot(U, np.dot(np.diag(S), VT))
    np.maximum(X_rec, 0, out=X_rec)   # enforce non‑negativity
    return X_rec


def _inverse_sqrt_transform(blended, libsize_sqrt):
    """
    Convert the √‑space, library‑size‑normalised matrix back to a
    count‑like matrix.

    Steps:
    1. Undo the per‑cell normalisation (multiply by the original √‑library size).
    2. Square the values.
    3. Subtract the 0.5 offset that was added before the sqrt transform.
    4. Clip negative values to zero.

    Parameters
    ----------
    blended : np.ndarray, shape (n_cells, n_genes)
        Diffused & blended √‑normalised matrix (rows sum to 1).
    libsize_sqrt : np.ndarray, shape (n_cells,)
        Per‑cell sums of the √‑transformed raw counts.

    Returns
    -------
    counts_est : np.ndarray, shape (n_cells, n_genes)
        Approximate denoised raw counts.
    """
    sqrt_est = blended * libsize_sqrt[:, None]
    counts_est = np.square(sqrt_est) - 0.5
    np.maximum(counts_est, 0, out=counts_est)
    return counts_est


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
    beta_shrink=0.05,
    shrink_thresh=1.0,
    blend_alpha=0.75,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=3.0,
    # ---- augmentation hyper‑parameters ---------------------------------
    pca_weight=0.20,
    pca_n_components=40,
    # --------------------------------------------------------------------
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    pipeline enhanced with:
    * dispersion‑based HVG selection,
    * correct inverse √‑transform (sqrt → counts),
    * a slightly larger diffusion time,
    * optional low‑rank PCA augmentation with a stronger weight,
    * tighter gene‑wise scaling,
    * conditional shrinkage of very small values.

    The routine respects the *reverse‑normalisation* principle (diffuse
    before re‑scaling) which is essential for keeping the Poisson loss low.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to ``graphtools.Graph``.  Reasonable defaults are chosen
        automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes for graph construction.
        If ``None`` → ``min(6000, int(0.30 * n_genes))``.

    beta_shrink, shrink_thresh :
        Parameters for the conditional small‑value shrinkage.

    blend_alpha : float in [0, 1] (default 0.75)
        Weight of the diffused matrix when blended with the raw normalised
        matrix (α * diffused + (1‑α) * raw).

    cumulative : bool, default True
        If ``True`` use the cumulative‑average diffusion; otherwise a single
        diffusion of power ``t`` is applied.

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters for the gene‑wise proportion scaling step.

    pca_weight : float in [0, 1] (default 0.20)
        Fraction of the PCA‑reconstructed HVG signal that is mixed into the
        blended diffusion matrix.  ``0`` disables the augmentation.

    pca_n_components : int, default 40
        Number of singular vectors kept for the low‑rank reconstruction.
        The actual number is capped by the data dimensions.

    verbose : bool, default ``False``
        If set, prints progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic sanity checks & defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset is too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    if knn is None:
        knn = max(20, int(0.03 * n_cells))      # a bit denser neighbourhood
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 8                                     # slightly longer diffusion

    if decay is None:
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    # sanity checks
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if not (0.0 <= pca_weight <= 1.0):
        raise ValueError("pca_weight must be between 0 and 1")
    if pca_n_components < 0:
        raise ValueError("pca_n_components must be non‑negative")

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, n_hvg={n_hvg},"
              f" blend_alpha={blend_alpha}, pca_weight={pca_weight},"
              f" pca_n_components={pca_n_components}")

    # --------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (row‑sum → 1)
    # --------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0               # protect against empty rows
    X_norm = X_sqrt / libsize_sqrt[:, None]            # each row now sums to 1

    # --------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph only)
    # --------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph with graphtools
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
    diff_op = graph.diff_op                     # row‑stochastic transition matrix

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not only the HVGs)
    # --------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # --------------------------------------------------------------
    # 6️⃣  Blend diffusion with the raw normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        blended = diffused

    # --------------------------------------------------------------
    # 7️⃣  Optional PCA‑based low‑rank augmentation (only on HVGs)
    # --------------------------------------------------------------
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
        else:
            if verbose:
                print("[magic_denoise] skipped PCA reconstruction (n_comp=0)")

    # --------------------------------------------------------------
    # 8️⃣  Inverse √‑transform (multiply *before* squaring)
    # --------------------------------------------------------------
    data = _inverse_sqrt_transform(blended, libsize_sqrt)

    # --------------------------------------------------------------
    # 9️⃣  OPTIONAL: gene‑wise proportion scaling (keeps global gene
    #    distribution identical to the original raw matrix)
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small values (helps Poisson loss)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # --------------------------------------------------------------
    # 🔢  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # --------------------------------------------------------------
    # ✅  Return dense ndarray of the same shape as the input
    # --------------------------------------------------------------
    return data
