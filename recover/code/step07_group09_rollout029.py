# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style diffusion denoiser (self‑contained)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd
from sklearn.metrics import mean_squared_error  # just for possible debugging


# ----------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. variance‑stabilised and library‑size normalised).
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


def _anscombe_transform(X):
    """
    Exact Anscombe variance‑stabilising transform for Poisson data.

    Y = 2 * sqrt( X + 3/8 )

    Parameters
    ----------
    X : np.ndarray, non‑negative

    Returns
    -------
    Y : np.ndarray, same shape as ``X`` (float64)
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe_transform(Y):
    """
    Approximate inverse of the Anscombe transform.

    X ≈ (Y / 2)² – 3/8

    The approximation is exact up to O(1/X) and works well for all
    practical count ranges.

    Parameters
    ----------
    Y : np.ndarray, float64

    Returns
    -------
    X_hat : np.ndarray, same shape as ``Y`` (non‑negative)
    """
    Y = np.asarray(Y, dtype=np.float64, copy=False)
    X_hat = (Y / 2.0) ** 2 - 3.0 / 8.0
    # Numerical artefacts can produce tiny negatives – clip to zero
    np.maximum(X_hat, 0.0, out=X_hat)
    return X_hat


def _diffuse_once(data, diff_op):
    """One diffusion step – matrix‑vector multiplication."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the average of the first (n_iter+1) diffusion powers:
        (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """
    Compress entries 0 < x < `thresh` by   x → x²/(x+β).

    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength (larger ⇒ stronger shrinkage).
    thresh : float, optional
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray with the same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


def _scale_by_gene_proportions(denoised, original,
                               lam=1.0, clip_min=0.25, clip_max=4.0):
    """
    Rescale each gene so that its total count matches the original marginal.

    The regulariser ``lam`` prevents division‑by‑zero; the clipping limits
    avoid extreme amplification of very low‑expressed genes.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still on the raw count scale).
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
    lam : float, optional
        Pseudo‑count added to numerator and denominator.
    clip_min, clip_max : float, optional
        Minimum / maximum allowed scaling factor per gene.

    Returns
    -------
    denoised : np.ndarray (modified in‑place)
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _scale_rows_to_target(matrix, target_row_sums,
                          clip_min=0.5, clip_max=2.0, eps=1e-12):
    """
    Scale each row so that its sum equals the corresponding target value.

    Parameters
    ----------
    matrix : np.ndarray, shape (n_cells, n_genes)
        Matrix to be rescaled (modified in‑place).
    target_row_sums : np.ndarray, shape (n_cells,)
        Desired row sums (e.g. original library sizes).
    clip_min, clip_max : float, optional
        Minimum / maximum allowed scaling factor per cell.
    eps : float
        Small constant to avoid division by zero.

    Returns
    -------
    matrix : np.ndarray (the same object, scaled in‑place)
    """
    cur = matrix.sum(axis=1)
    scale = np.divide(target_row_sums, cur + eps,
                      out=np.ones_like(target_row_sums), where=cur > eps)
    np.clip(scale, clip_min, clip_max, out=scale)
    matrix *= scale[:, None]
    return matrix


def _pca_reconstruct_hvg(X_norm, hvgs, n_components, random_state):
    """
    Low‑rank reconstruction of the HVG sub‑matrix using randomized SVD.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised variance‑stabilised matrix.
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
        power_iteration_normalizer='auto',
    )
    # Reconstruction: (U * S) @ VT
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)
    return X_rec


def _pca_reconstruct_full(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of the full matrix (all genes) using randomized SVD.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised variance‑stabilised matrix.
    n_components : int
        Number of singular vectors to retain.
    random_state : np.random.RandomState

    Returns
    -------
    X_rec : np.ndarray, shape (n_cells, n_genes)
        Non‑negative low‑rank reconstruction of the full matrix.
    """
    if n_components <= 0:
        return np.empty((X_norm.shape[0], X_norm.shape[1]), dtype=np.float64)

    U, S, VT = randomized_svd(
        X_norm,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer='auto',
    )
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)
    return X_rec


# ----------------------------------------------------------------------
#  Main denoising routine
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
    beta_shrink=0.30,
    shrink_thresh=0.25,
    blend_alpha=0.70,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.25,
    gene_scale_clip_max=4.0,
    # refined hyper‑parameters
    pca_weight=0.40,
    pca_n_components=80,
    full_pca_weight=0.20,
    full_pca_n_components=30,
    per_cell_scaling=True,
    cell_scal_clip_min=0.5,
    cell_scal_clip_max=2.0,
    transform='anscombe',  # 'anscombe' (default) or 'sqrt'
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style diffusion denoiser for raw scRNA‑seq count matrices.

    The pipeline follows the *reverse‑normalisation* principle:
    - Apply a variance‑stabilising transform (Anscombe by default),
    - Normalise rows (library‑size normalisation in transformed space),
    - Build a K‑NN cell‑cell graph and diffuse,
    - Optionally blend the diffused matrix with the raw normalised matrix,
    - Augment diffusion with low‑rank PCA reconstructions (HVG‑only and optional full‑matrix),
    - Invert the variance‑stabilising transform,
    - Apply gene‑wise proportion scaling,
    - Re‑scale each cell to its original library size,
    - Shrink tiny positive values to improve Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters passed to :class:`graphtools.Graph`. Reasonable defaults are chosen.

    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(6000, 0.35·n_genes)``.

    beta_shrink, shrink_thresh :
        Parameters for the conditional small‑value shrinkage.

    blend_alpha : float in [0, 1]
        Weight of the diffused matrix when blended with the raw normalised one.

    cumulative : bool, default True
        Use the cumulative‑average diffusion (`True`) or a single‑step diffusion
        (`False`).

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters for the gene‑wise proportion scaling step.

    pca_weight : float in [0, 1]
        Fraction of the HVG‑only PCA reconstruction mixed into the diffusion output.
        ``0`` disables the HVG‑only PCA augmentation.

    pca_n_components : int
        Number of singular vectors kept for the HVG‑only low‑rank reconstruction.

    full_pca_weight : float in [0, 1]
        Weight of the *full‑matrix* low‑rank PCA reconstruction (applied after the HVG‑only step).
        ``0`` disables this additional augmentation.

    full_pca_n_components : int
        Number of singular vectors for the full‑matrix low‑rank reconstruction.

    per_cell_scaling : bool, default True
        After the inverse transform, force each cell’s total count to equal the original library size.

    cell_scal_clip_min, cell_scal_clip_max :
        Minimum / maximum allowed per‑cell scaling factors when ``per_cell_scaling`` is enabled.

    transform : {'anscombe', 'sqrt'}
        Which variance‑stabilising transform to use.  ``'anscombe'`` is recommended.

    verbose : bool, default ``False``
        Print progress information when set.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float non‑negative denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic sanity checks and defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))   # a bit tighter than 2 %
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 3  # reduced diffusion time – less over‑smoothing

    if decay is None:
        decay = 0.30  # a little tighter to keep local structure

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.35 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    # sanity checks for blending / PCA weights
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if not (0.0 <= pca_weight <= 1.0):
        raise ValueError("pca_weight must be between 0 and 1")
    if not (0.0 <= full_pca_weight <= 1.0):
        raise ValueError("full_pca_weight must be between 0 and 1")
    if pca_n_components < 0:
        raise ValueError("pca_n_components must be non‑negative")
    if full_pca_n_components < 0:
        raise ValueError("full_pca_n_components must be non‑negative")
    if transform not in {"anscombe", "sqrt"}:
        raise ValueError("transform must be 'anscombe' or 'sqrt'")

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}, n_pca={n_pca},")
        print("[magic_denoise] blend_alpha=", blend_alpha,
              "pca_weight=", pca_weight, "full_pca_weight=", full_pca_weight)

    # --------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Anscombe or sqrt)
    # --------------------------------------------------------------
    if transform == "anscombe":
        X_vs = _anscombe_transform(X_arr)
    else:  # sqrt (fallback, kept for completeness)
        X_vs = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in variance‑stable space (rows → sum = 1)
    # --------------------------------------------------------------
    libsize_vs = X_vs.sum(axis=1)
    libsize_vs[libsize_vs == 0] = 1.0
    X_norm = X_vs / libsize_vs[:, None]

    # --------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised matrix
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
    # 6️⃣  Blend diffusion with raw normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        blended = diffused

    # --------------------------------------------------------------
    # 7️⃣  HVG‑only PCA low‑rank augmentation (optional)
    # --------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] HVG‑PCA on", hvgs.size,
                      "genes with", n_comp, "components")
            pca_rec = _pca_reconstruct_hvg(X_norm, hvgs, n_comp, random_state=rnd)
            blended[:, hvgs] = (
                (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec
            )
        else:
            if verbose:
                print("[magic_denoise] skipped HVG‑PCA (n_comp=0)")

    # --------------------------------------------------------------
    # 8️⃣  Full‑matrix PCA low‑rank augmentation (optional)
    # --------------------------------------------------------------
    if full_pca_weight > 0.0:
        max_possible_full = min(blended.shape[0] - 1, blended.shape[1] - 1)
        n_comp_full = min(full_pca_n_components, max_possible_full)
        if n_comp_full > 0:
            if verbose:
                print("[magic_denoise] full‑matrix PCA with", n_comp_full,
                      "components")
            full_pca_rec = _pca_reconstruct_full(blended, n_comp_full,
                                                 random_state=rnd)
            blended = (
                (1.0 - full_pca_weight) * blended + full_pca_weight * full_pca_rec
            )
        else:
            if verbose:
                print("[magic_denoise] skipped full‑matrix PCA (n_comp_full=0)")

    # --------------------------------------------------------------
    # 9️⃣  Inverse variance‑stabilising transform → (approx.) counts
    # --------------------------------------------------------------
    # Re‑apply the per‑cell library size (in variance‑stable units)
    data_vs = blended * libsize_vs[:, None]

    if transform == "anscombe":
        data_counts = _inverse_anscombe_transform(data_vs)
    else:
        data_counts = np.square(data_vs)  # sqrt‑inverse (when transform='sqrt')

    # --------------------------------------------------------------
    # 🔟  Gene‑wise proportion scaling (keeps global gene distribution)
    # --------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        data_counts = _scale_by_gene_proportions(
            denoised=data_counts,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Per‑cell library re‑scaling (rows → original sums)
    # --------------------------------------------------------------
    if per_cell_scaling:
        if verbose:
            print("[magic_denoise] applying per‑cell library re‑scaling")
        target_row_sums = X_arr.sum(axis=1).astype(np.float64)  # original library sizes
        data_counts = _scale_rows_to_target(
            matrix=data_counts,
            target_row_sums=target_row_sums,
            clip_min=cell_scal_clip_min,
            clip_max=cell_scal_clip_max,
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of tiny values (helps Poisson loss)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data_counts = _shrink_small_values_conditional(
            data_counts, beta_shrink, shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(data_counts, 0, out=data_counts)

    # --------------------------------------------------------------
    # ✅  Return denoised matrix (dense ndarray, same shape as input)
    # --------------------------------------------------------------
    return data_counts
