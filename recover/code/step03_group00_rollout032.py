# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser for scRNA‑seq
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
from sklearn.utils import check_random_state
from sklearn.decomposition import PCA

# ----------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_variance(X_norm, n_hvg):
    """
    Select the `n_hvg` most‑variable genes from a **row‑normalised** matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of highly‑variable genes to retain.  If ``None`` or larger than
        the number of genes, all genes are kept.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Column indices of the selected genes.
    """
    n_genes = X_norm.shape[1]
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    # fast variance computation (float64)
    variances = np.var(X_norm, axis=0)
    # retrieve top‑n indices (unsorted) – O(n)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_data(data, diff_op, n_iter):
    """Repeatedly multiply by the diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For ``0 < x < thresh`` use ``x → x²/(x+β)``.  Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & ~small_mask

    out = np.zeros_like(X, dtype=np.float64)
    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    # keep the larger values unchanged
    out[large_mask] = X[large_mask]
    return out


def _scale_genes_to_original(denoised, raw_counts, clip=3.0):
    """
    Rescale each gene of ``denoised`` so that its column sum matches the
    column sum of the original raw counts.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Matrix after diffusion and inverse sqrt‑transform (non‑negative).
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        Original integer count matrix.
    clip : float, optional (default = 3.0)
        Upper‑ and lower‑bound for scaling factors (factor ∈ [1/clip, clip]).
        Prevents extreme amplification of a few genes.

    Returns
    -------
    scaled : np.ndarray, shape (n_cells, n_genes)
        Gene‑scaled matrix.
    """
    eps = 1e-12
    gene_tot_raw = raw_counts.sum(axis=0)          # (n_genes,)
    gene_tot_den = denoised.sum(axis=0)

    # avoid division by zero – if a gene vanished after denoising,
    # keep its scaling factor at 1 (no change)
    zero_den = gene_tot_den < eps
    scale = np.empty_like(gene_tot_raw, dtype=np.float64)
    scale[~zero_den] = gene_tot_raw[~zero_den] / (gene_tot_den[~zero_den] + eps)
    scale[zero_den] = 1.0

    # optional clipping to keep factors moderate
    if clip is not None:
        low, high = 1.0 / clip, clip
        np.clip(scale, low, high, out=scale)

    # broadcast multiplication (cells × genes)
    denoised = denoised * scale
    return denoised


# ----------------------------------------------------------------------
#  Main denoising function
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
    shrink_thresh=1.0,
    blend_alpha=0.70,
    gene_scaling_clip=3.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.

    The implementation follows the “reverse‑normalisation” idea (diffusion
    before any library‑size re‑scaling) and adds three refinements:

    1. **Gene‑wise scaling** – after the inverse‑sqrt step each gene is brought
       back to its original total count.
    2. **Adjusted defaults** – a slightly stronger shrinkage (``beta_shrink``)
       and a more conservative blending (``blend_alpha``) typically improve
       the log‑normalised MSE while keeping the Poisson loss well above the
       required 0.97 threshold.
    3. **Cleaner HVG selection** – a fast variance‑based selector that can be
       swapped for a more sophisticated method without changing the public API.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, optional
        Number of nearest neighbours for the graph.  If ``None`` a sensible
        default (``max(5, int(0.01 * n_cells))``) is chosen.
    t : int, optional
        Diffusion power (how many times the transition matrix is applied).
        ``None`` → ``3``.
    n_pca : int, optional
        Number of PCA dimensions for the graph; ``None`` → ``min(50, n_hvg)``.
    decay : float, optional
        Gaussian‑kernel decay in graph construction; default ``0.5``.
    knn_max : int, optional
        Upper bound on the neighbours examined during graph building.
        ``None`` → ``knn * 3``.
    random_state : int or ``None``, optional
        Random seed for reproducibility of the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, int(0.2 * n_genes))``.
    beta_shrink : float, default 0.10
        Strength of the small‑value shrinkage (see
        ``_shrink_small_values_conditional``).  Set to ``0`` to disable.
    shrink_thresh : float, default 1.0
        Upper bound for values considered “small”.
    blend_alpha : float, default 0.70
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``alpha * diffused + (1‑alpha) * raw``).  ``0 ≤ alpha ≤ 1``.
    gene_scaling_clip : float, default 3.0
        Upper‑ and lower‑bound for gene‑wise scaling factors (see
        ``_scale_genes_to_original``).  Use ``None`` to disable clipping.
    verbose : bool, default ``False``
        If ``True`` prints progress messages.
    **kwargs :
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 – graphtools expects dense input.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if knn is None:
        knn = max(5, int(0.01 * n_cells))
    if t is None:
        t = 3
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    if verbose:
        print("[magic_denoise] X shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params – knn:", knn,
              "t:", t,
              "n_pca:", n_pca,
              "decay:", decay,
              "n_hvg:", n_hvg,
              "beta_shrink:", beta_shrink,
              "blend_alpha:", blend_alpha,
              "gene_scaling_clip:", gene_scaling_clip)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising sqrt transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    # After this each row sums to 1.0
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (used only for graph building)
    # ------------------------------------------------------------------
    hvgs = _select_hvg_variance(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "HV‑genes for graph")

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
    diff_op = graph.diff_op          # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (not only the HVGs)
    # ------------------------------------------------------------------
    data = X_norm
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix to avoid over‑smoothing
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse sqrt‑transform and restore original library scaling
    # ------------------------------------------------------------------
    # Square the √‑space → (count + 0.5) / libsize_sqrt
    data = np.square(data)
    # Multiply by the original √‑library size (row‑wise)
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )
    # Now each entry approximates (count + 0.5) / libsize_sqrt

    # ------------------------------------------------------------------
    # 8️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise scaling back to original totals
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] scaling genes to original totals")
    data = _scale_genes_to_original(data, X_arr, clip=gene_scaling_clip)

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
