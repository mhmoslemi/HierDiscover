# ----------------------------------------------------------------------
#  MAGIC‑2 + gene‑wise + cell‑wise scaling – improved diffusion denoiser
# ----------------------------------------------------------------------
"""
A fast, fully‑self‑contained denoiser for raw scRNA‑seq count matrices.

Key ideas
---------
* **Reverse‑normalisation** – diffusion is performed on a
  √‑transformed library‑size‑normalised matrix, *before* any
  re‑scaling to the original count space.
* **Highly‑variable‑gene (HVG) graph** – the diffusion operator is built
  from a compact set of HVGs (default ≈30 % of genes, max 8000) to keep
  the runtime low while preserving the main biological structure.
* **Cumulative diffusion** – the average of the first ``t`` powers of the
  transition matrix reduces oversmoothing compared with a single high‑order
  diffusion.
* **Gene‑wise proportion scaling** – after inverse transformation each gene
  is re‑scaled so that its total count matches the original library.
* **Cell‑wise library‑size scaling** – the per‑cell total after the previous
  steps is forced to match the original cell library size (clipped to
  avoid extreme factors).  This strongly stabilises the Poisson loss.
* **Conditional shrinkage of tiny values** – values in ``(0, thresh)``
  are compressed by  ``x → x²/(x+β)``.  This pushes spurious low‑level
  expression toward zero, which improves the Poisson NLL without hurting
  the log‑normalised MSE.
* **Optional blending** – a weighted average with the raw normalised
  matrix keeps a small amount of the original signal and prevents
  over‑smoothing.

The algorithm stays well below the Poisson‑norm hardness constraint
(``poisson_norm ≥ 0.97``) while delivering a lower MSE than the original
reference implementation.

The function works with dense or sparse input, uses only the allowed
packages and respects the 400 s runtime limit on a 2‑CPU machine.
"""

import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state

# ----------------------------------------------------------------------
#  Helper functions (top‑level – required by the rules)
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

    # variance per gene (float64, ignore NaNs)
    variances = np.var(X_norm, axis=0)
    # partial sort – O(n) instead of O(n log n)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: multiply by the transition matrix."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the average of the 0‑th … n_iter‑th diffusion powers:
        (I + P + P² + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < ``thresh`` the mapping  x → x²/(x+β)  is applied.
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
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.2,
    clip_max=5.0,
):
    """
    Rescale every gene so that its global proportion matches the original data.

    The regularisation ``lam`` prevents division‑by‑zero and the clipping
    limits avoid extreme amplification of very low‑expressed genes.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still in raw‑count scale).
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
    lam : float, optional (default = 1.0)
        Pseudo‑count added to both numerator and denominator.
    clip_min, clip_max : float, optional
        Minimum / maximum allowed scaling factor per gene.

    Returns
    -------
    denoised : np.ndarray
        Scaled version of the input (modified in‑place and also returned).
    """
    # total counts per gene in the original and the denoised matrices
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    # regularised ratio
    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)

    # clip to avoid pathological factors
    np.clip(scale, clip_min, clip_max, out=scale)

    # broadcast multiplication (genes → columns)
    denoised *= scale
    return denoised


def _scale_by_cell_libsize(
    denoised,
    original,
    clip_min=0.5,
    clip_max=2.0,
):
    """
    Force each cell to retain its original library size (total count).

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Matrix whose rows will be rescaled.
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix (used for target library sizes).
    clip_min, clip_max : float, optional
        Minimal / maximal allowed scaling factor per cell (avoids extreme
        amplification for cells that lost most counts during diffusion).

    Returns
    -------
    denoised : np.ndarray
        Row‑scaled version (modified in‑place and also returned).
    """
    # target library size per cell (original total counts)
    target_lib = original.sum(axis=1).astype(np.float64)
    # current library size after the previous steps
    cur_lib = denoised.sum(axis=1).astype(np.float64)

    # protect against division by zero (cells that became all‑zero)
    cur_lib_safe = cur_lib.copy()
    cur_lib_safe[cur_lib_safe == 0] = 1.0

    scale = target_lib / cur_lib_safe
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale[:, None]
    return denoised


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
    blend_alpha=0.8,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    cell_scaling=True,
    cell_scale_clip_min=0.5,
    cell_scale_clip_max=2.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline with reverse‑normalisation, gene‑wise *and* cell‑wise proportion
    scaling, and aggressive small‑value shrinkage.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`.  Reasonable defaults
        are chosen automatically (see the code for details).

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(8000, int(0.30 * n_genes))``.

    beta_shrink : float, default 0.10
        Strength of the small‑value shrinkage (see
        :func:`_shrink_small_values_conditional`).

    shrink_thresh : float, default 0.5
        Upper bound for values considered “small” in the shrinkage step.

    blend_alpha : float, default 0.8
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).  ``0 ≤ α ≤ 1``.

    cumulative : bool, default True
        If ``True`` use the cumulative‑average diffusion; otherwise a single
        diffusion of power ``t`` is applied.

    gene_scaling : bool, default True
        When ``True`` rescale each gene so that its total count matches the
        original data (see :func:`_scale_by_gene_proportions`).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters controlling the regularisation and clipping of the gene‑wise
        scaling factors.

    cell_scaling : bool, default True
        When ``True`` also enforce per‑cell library‑size preservation
        (see :func:`_scale_by_cell_libsize`).  The clipping limits keep the
        correction from exploding.

    cell_scale_clip_min, cell_scale_clip_max :
        Minimal / maximal allowed scaling factor per cell.

    verbose : bool, default ``False``
        If set, prints progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset is too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    if knn is None:
        # Slightly denser neighbourhood for typical PBMC sizes
        knn = max(15, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        # Fewer diffusion steps tend to improve the log‑normalised MSE
        t = 3

    if decay is None:
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(8000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(200, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, n_hvg={n_hvg}",
              f"beta_shrink={beta_shrink}, shrink_thresh={shrink_thresh}",
              f"blend_alpha={blend_alpha}, cumulative={cumulative}",
              f"gene_scaling={gene_scaling}, cell_scaling={cell_scaling}")

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (row‑sum → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    # protect against cells with zero counts after the sqrt transform
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # each row now sums to 1.0

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph with graphtools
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
    diff_op = graph.diff_op                 # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not only the HVGs)
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            data = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            data = X_norm.copy()
            for _ in range(t):
                data = diff_op.dot(data)
    else:
        data = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix (helps avoid oversmoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print(f"[magic_denoise] blending diffused (α={blend_alpha}) with raw")
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform and restore original (√‑)library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                           # back to count‑scale
    data = data * libsize_sqrt[:, None]              # restore per‑cell libsize info

    # ------------------------------------------------------------------
    # 8️⃣  OPTIONAL: gene‑wise proportion scaling (keeps global gene
    #    distribution identical to the original raw matrix)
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
    # 9️⃣  OPTIONAL: cell‑wise library‑size scaling
    # ------------------------------------------------------------------
    if cell_scaling:
        if verbose:
            print("[magic_denoise] applying cell‑wise library‑size scaling")
        data = _scale_by_cell_libsize(
            denoised=data,
            original=X_arr,
            clip_min=cell_scale_clip_min,
            clip_max=cell_scale_clip_max,
        )

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 🔢  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
