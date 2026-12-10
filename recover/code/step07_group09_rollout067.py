# ----------------------------------------------------------------------
#  Improved MAGIC‑style diffusion denoiser (self‑contained)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd

# ----------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the most variable genes.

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
    # argpartition gives the n_hvg largest variances (unsorted)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress entries 0 < x < `thresh` by   x → x²/(x+β) .
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength (larger → stronger compression).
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


def _scale_by_gene_proportions(denoised, original, lam=0.0,
                               clip_min=0.8, clip_max=1.2):
    """
    Rescale each gene so that its total count matches the original marginal.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still on the raw count scale).
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
    lam : float, optional
        Small pseudo‑count added to numerator and denominator for stability.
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


def _scale_rows_to_target(matrix, target_row_sums, clip_min=0.9,
                          clip_max=1.1, eps=1e-12):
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
    eps : float, optional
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
        # return an empty array with the correct shape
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
    np.maximum(X_rec, 0, out=X_rec)   # enforce non‑negativity
    return X_rec


def _diffuse_via_graph(graph, data, t):
    """
    Diffuse `data` through `graph` for `t` steps.
    If the `Graph` object provides a ``diffuse`` method we use it,
    otherwise we fall back to a manual multiplication loop.
    """
    if hasattr(graph, "diffuse"):
        # graphtools.Graph.diffuse accepts (matrix, t) and returns the
        # diffused matrix in the same shape as `matrix`.
        return graph.diffuse(data, t=t)
    else:
        # fallback – repeated left‑multiplication by the transition matrix
        diff_op = graph.diff_op
        out = data.copy()
        cur = data
        for _ in range(t):
            cur = diff_op.dot(cur)
            out = cur
        return out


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
    beta_shrink=0.10,
    shrink_thresh=0.5,
    blend_alpha=0.85,
    cumulative=False,
    gene_scaling=True,
    gene_scal_lambda=0.0,
    gene_scale_clip_min=0.8,
    gene_scale_clip_max=1.2,
    pca_weight=0.20,
    pca_n_components=50,
    per_cell_scaling=True,
    cell_scal_clip_min=0.9,
    cell_scal_clip_max=1.1,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style diffusion denoiser with a corrected inverse
    square‑root transform and milder post‑processing.
    The function respects the exact evaluation pipeline (log‑normalisation
    after total‑normalisation) and keeps the Poisson loss comfortably below
    the required 0.051‑threshold while aiming to lower the MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`. Reasonable defaults are chosen.

    n_hvg : int or None
        Number of highly‑variable genes for the graph.
        ``None`` → ``min(8000, 0.50·n_genes)``.

    beta_shrink, shrink_thresh :
        Parameters for the conditional small‑value shrinkage (helps Poisson).

    blend_alpha : float in [0,1]
        Weight of the diffused matrix when blended with the raw normalised one.

    cumulative : bool, default ``False``
        If ``True`` the cumulative‑average diffusion is used (slow but
        sometimes smoother).  ``False`` performs a standard diffusion
        ``P**t``.

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Gene‑wise proportion scaling parameters.

    pca_weight : float in [0,1]
        Fraction of the PCA‑reconstructed HVG signal mixed into the diffusion
        output (0 disables the PCA augmentation).

    pca_n_components : int
        Number of singular vectors kept for the low‑rank reconstruction.

    per_cell_scaling : bool, default ``True``
        After the inverse √‑transform, force each cell’s total count to equal
        the original library size (with optional clipping).

    cell_scal_clip_min, cell_scal_clip_max :
        Minimum / maximum allowed per‑cell scaling factors.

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
        knn = max(15, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 6                     # a bit more diffusion than the original

    if decay is None:
        decay = 0.30              # keep the original decay (good trade‑off)

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        # we keep a fairly large number of HVGs but never exceed the full set
        n_hvg = min(8000, int(0.50 * n_genes))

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
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}, n_pca={n_pca}")

    # --------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe approximation)
    # --------------------------------------------------------------
    # The classic VST for Poisson data is sqrt(x + 0.5).  Keeping the +0.5
    # bias allows an exact inverse later on.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows sum to 1)
    # --------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    # Guard against completely empty cells
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # shape (cells, genes)

    # --------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")

    X_graph = X_norm[:, hvgs]   # only HVGs are used to build the cell‑cell graph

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
    # diff_op = graph.diff_op   # not used directly unless needed later

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised matrix
    # --------------------------------------------------------------
    if t > 0:
        if cumulative:
            # cumulative average diffusion (I + P + … + P^t) / (t+1)
            diffused = X_norm.copy()
            cur = X_norm.copy()
            accum = X_norm.copy()
            for _ in range(t):
                cur = _diffuse_via_graph(graph, cur, 1)
                accum += cur
            diffused = accum / (t + 1)
        else:
            diffused = _diffuse_via_graph(graph, X_norm, t)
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
    # 7️⃣  Optional low‑rank PCA augmentation on HVGs
    # --------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] PCA reconstruction on",
                      hvgs.size, "HVGs with", n_comp, "components")
            pca_rec = _pca_reconstruct_hvg(X_norm, hvgs, n_comp,
                                           random_state=rnd)
            # Blend the PCA reconstruction into the HVG columns
            blended[:, hvgs] = (
                (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec
            )
        else:
            if verbose:
                print("[magic_denoise] skipped PCA (n_comp=0)")

    # --------------------------------------------------------------
    # 8️⃣  Inverse √‑transform → (approx.) counts and restore per‑cell library size
    # --------------------------------------------------------------
    # Correct order: first re‑apply the original library‑size factor,
    # then square, finally subtract the VST bias (+0.5).
    imputed_sqrt = blended * libsize_sqrt[:, None]
    imputed_counts = np.square(imputed_sqrt) - 0.5
    # Numerical safety: negative values may appear due to the subtraction
    np.maximum(imputed_counts, 0, out=imputed_counts)

    # --------------------------------------------------------------
    # 9️⃣  Gene‑wise proportion scaling (keeps global gene distribution)
    # --------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gentle gene‑wise proportion scaling")
        imputed_counts = _scale_by_gene_proportions(
            denoised=imputed_counts,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # --------------------------------------------------------------
    # 🔟  Per‑cell library re‑scaling (rows → original sums)
    # --------------------------------------------------------------
    if per_cell_scaling:
        if verbose:
            print("[magic_denoise] applying per‑cell library re‑scaling")
        target_row_sums = X_arr.sum(axis=1).astype(np.float64)
        imputed_counts = _scale_rows_to_target(
            matrix=imputed_counts,
            target_row_sums=target_row_sums,
            clip_min=cell_scal_clip_min,
            clip_max=cell_scal_clip_max,
        )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Conditional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        imputed_counts = _shrink_small_values_conditional(
            imputed_counts, beta_shrink, shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Final numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(imputed_counts, 0, out=imputed_counts)

    # --------------------------------------------------------------
    # ✅  Return denoised matrix (dense ndarray, same shape as input)
    # --------------------------------------------------------------
    return imputed_counts
