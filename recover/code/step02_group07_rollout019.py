# ----------------------------------------------------------------------
#  Imports (allowed libraries only)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import warnings

# ----------------------------------------------------------------------
#  Helper utilities
# ----------------------------------------------------------------------
def _default_knn(n_cells):
    """Square‑root rule – a sensible default for the number of neighbours."""
    return max(5, int(np.sqrt(n_cells)))


def _choose_solver(n_cells, max_exact=3000):
    """Select exact diffusion for modest data sizes, otherwise approximate."""
    return "exact" if n_cells <= max_exact else "approximate"


def _default_t(n_cells):
    """Adaptive diffusion time – longer diffusion for larger data‑sets."""
    if n_cells < 2000:
        return 2
    if n_cells < 8000:
        return 4
    return 5


def _select_hvgs_dispersion(mat, n_hvg):
    """
    Highly‑variable‑gene selection based on dispersion (variance / mean).

    Parameters
    ----------
    mat : ndarray, shape (n_cells, n_genes)
        Normalised data (typically sqrt‑normalised).
    n_hvg : int or None
        Number of genes to keep.  ``None`` returns all genes.

    Returns
    -------
    idx : ndarray of int, shape (n_selected,)
        Sorted column indices of the selected genes.
    """
    n_cells, n_genes = mat.shape
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes)

    # mean and variance per gene (float64 for stability)
    gene_mean = np.mean(mat, axis=0)
    gene_var = np.var(mat, axis=0)

    # Dispersion – avoid division by zero
    eps = 1e-12
    disp = gene_var / (gene_mean + eps)

    # Take the top‑n_hvg genes by dispersion
    top_idx = np.argpartition(disp, -n_hvg)[-n_hvg:]
    return np.sort(top_idx)


def _diffuse(mat, steps, diff_op):
    """
    Apply the diffusion operator `steps` times.
    Works for both sparse and dense `diff_op`.
    """
    out = mat
    for _ in range(steps):
        if sp.issparse(diff_op):
            out = diff_op.dot(out)
        else:
            out = np.dot(diff_op, out)
    return out


def _gene_marginal_scaling(denoised, original, eps=1e-12, clip=None):
    """
    Rescale each gene of ``denoised`` so that its column sum matches the
    corresponding column sum of ``original``.

    Parameters
    ----------
    denoised : ndarray, shape (n_cells, n_genes)
        Matrix after inverse variance‑stabilising transform.
    original : ndarray, shape (n_cells, n_genes)
        Raw count matrix (used only for its column sums).
    eps : float
        Small constant to avoid division by zero.
    clip : tuple (low, high) or None
        Optional clipping of scaling factors to avoid extreme inflations.
        If ``None`` no clipping is applied.

    Returns
    -------
    scaled : ndarray, shape (n_cells, n_genes)
        Column‑scaled version of ``denoised``.
    """
    # original gene totals (float64)
    gene_sum_orig = original.sum(axis=0)
    gene_sum_den = denoised.sum(axis=0)

    scale = gene_sum_orig / (gene_sum_den + eps)

    if clip is not None:
        low, high = clip
        scale = np.clip(scale, low, high)

    # Broadcast scaling over rows
    return denoised * scale[None, :]


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=30,
    n_hvg=2000,
    solver=None,
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    weight_short=0.25,
    weight_long=0.75,
    eps=1e-5,
    blend_raw=False,
    blend_alpha=0.05,
    gene_scaling=True,
    scaling_clip=(0.5, 2.0),
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts using a MAGIC‑style diffusion
    (reverse‑normalisation order) with several improvements:

    * Dispersion‑based HVG selection.
    * Adaptive diffusion time (`t`) based on the number of cells.
    * Higher weight on the long diffusion.
    * Gene‑wise marginal scaling after the inverse transform.
    * Optional tiny blending with the raw counts.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, optional
        Number of neighbours for the affinity graph.  If ``None``,
        defaults to ``max(5, sqrt(n_cells))``.
    t : int or None, optional
        Diffusion time for the “long” diffusion.  If ``None`` an
        adaptive value based on number of cells is used.
    n_pca : int or None, default 30
        Number of principal components used inside ``graphtools``.
        ``None`` skips PCA.
    n_hvg : int or None, default 2000
        Number of highly‑variable genes to retain for graph construction.
        ``None`` means use all genes.
    solver : {``'exact'``, ``'approximate'``}, optional
        Force a diffusion solver.  ``None`` lets the function decide.
    decay : float, default 0.5
        Kernel decay – values < 1 down‑weight distant neighbours.
    knn_max : int, optional
        Upper bound on the number of neighbours considered when building
        the graph.  ``None`` defaults to ``3 * knn``.
    random_state : int or np.random.RandomState, optional
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores for graph construction.
    weight_short, weight_long : float, default 0.25 / 0.75
        Relative contribution of the short (t = 1) and the long diffusion.
        They are normalised internally.
    eps : float, default 1e‑5
        Minimal value added after the inverse square‑root transform to avoid
        exact zeros (helps Poisson NLL).
    blend_raw : bool, default False
        If ``True`` blend the denoised matrix with the original counts.
    blend_alpha : float ∈ [0,1], default 0.05
        Weight of the denoised matrix when ``blend_raw`` is ``True``.
        A small value keeps Poisson loss low while often improving MSE.
    gene_scaling : bool, default True
        Whether to re‑scale each gene to its original marginal sum.
    scaling_clip : tuple or None, default (0.5, 2.0)
        Optional clipping of the gene‑wise scaling factors.
    verbose : bool, default False
        Print basic diagnostics.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float matrix of denoised counts ready for evaluation.
    """
    # ------------------------------------------------------------------
    # 1.  Basic preparation – dense float64 array
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X.shape

    # ------------------------------------------------------------------
    # 2.  Variance‑stabilising transform (square‑root) + library‑size
    #     normalisation (the “reverse” order)
    # ------------------------------------------------------------------
    # sqrt(VST) – works well for Poisson‑distributed UMI counts
    X_sqrt = np.sqrt(X)

    # Normalise each cell to sum = 1 in sqrt‑space; keep the original
    # library sizes (the sum of sqrt‑counts per cell)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )   # X_norm rows sum to 1, libsize.shape == (cells,)

    # ------------------------------------------------------------------
    # 3.  Hyper‑parameter defaults (overridable)
    # ------------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        n_pca = None          # skip PCA if we ask for more components than genes

    if solver is None:
        solver = _choose_solver(n_cells)

    if t is None:
        t = _default_t(n_cells)

    # ------------------------------------------------------------------
    # 4.  Gene selection for graph construction (dispersion‑based HVGs)
    # ------------------------------------------------------------------
    hvgs_idx = _select_hvgs_dispersion(X_norm, n_hvg)

    # ------------------------------------------------------------------
    # 5.  Build the affinity graph using the selected genes
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] building graph "
              f"(cells={n_cells}, genes={n_genes}, knn={knn}, t={t})")

    graph = graphtools.Graph(
        X_norm[:, hvgs_idx],
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                     # row‑stochastic, sparse or dense

    # ------------------------------------------------------------------
    # 6.  Diffusion – short (t=1) and long (t) are blended
    # ------------------------------------------------------------------
    data = X_norm                               # data to be diffused (sqrt‑norm)

    # short diffusion (t = 1)
    short = _diffuse(data, 1, diff_op)

    # long diffusion (user supplied t, ignore if t <= 0)
    if t and t > 0:
        long = _diffuse(data, t, diff_op)
    else:
        long = data.copy()

    # Normalise the blending weights
    w_short = float(weight_short)
    w_long = float(weight_long)
    w_sum = w_short + w_long
    if w_sum == 0:
        raise ValueError("At least one of weight_short / weight_long must be > 0")
    w_short /= w_sum
    w_long  /= w_sum

    # Blend the two diffusions
    data_imputed = w_short * short + w_long * long

    # ------------------------------------------------------------------
    # 7.  Inverse variance‑stabilising transform and re‑inject library size
    # ------------------------------------------------------------------
    # invert sqrt (Anscombe) – still floating point
    data_imputed = np.square(data_imputed)

    # Multiply by the original per‑cell library size (still in sqrt‑space)
    data_imputed = data_imputed * libsize[:, None]

    # ------------------------------------------------------------------
    # 8.  Optional gene‑wise marginal scaling
    # ------------------------------------------------------------------
    if gene_scaling:
        data_imputed = _gene_marginal_scaling(
            data_imputed,
            X,
            eps=1e-12,
            clip=scaling_clip,
        )

    # ------------------------------------------------------------------
    # 9.  Post‑processing – tiny epsilon, optional blending with raw counts
    # ------------------------------------------------------------------
    data_imputed = np.maximum(data_imputed, eps)

    if blend_raw:
        # Linear blend with original raw counts (both on the same scale)
        data_imputed = blend_alpha * data_imputed + (1.0 - blend_alpha) * X

    # ------------------------------------------------------------------
    # 10.  Return the denoised matrix (same shape as the input)
    # ------------------------------------------------------------------
    return data_imputed
