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
def _default_knn(n_cells, factor=1.5):
    """Return a sensible default number of neighbours.
    The classic sqrt rule multiplied by *factor* (default 1.5)."""
    return max(5, int(np.sqrt(n_cells) * factor))


def _choose_solver(n_cells, max_exact=3000):
    """Select exact diffusion for modest data sizes, otherwise approximate."""
    return "exact" if n_cells <= max_exact else "approximate"


def _select_hvgs(mat, n_hvg):
    """
    Return the column indices of the `n_hvg` most variable genes.
    Simple variance‑based selection – fast and works well for graph building.
    """
    n_cells, n_genes = mat.shape
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes)

    gene_var = np.var(mat, axis=0)
    top_idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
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


def _sqrt_transform(X, offset):
    """Anscombe‐style VST: sqrt(x + offset)."""
    return np.sqrt(X + offset)


def _inverse_sqrt_transform(Y, offset):
    """Inverse of the above transform (y² – offset), clipped at zero."""
    X = np.square(Y) - offset
    return np.maximum(X, 0.0)


def _scale_to_library(X, target_libsize, eps=1e-12):
    """
    Rescale each cell so that its total count equals the supplied
    `target_libsize` (the original library size of the cell).
    """
    row_sum = X.sum(axis=1)
    scale = target_libsize / np.maximum(row_sum, eps)
    return X * scale[:, None]


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=5,
    n_pca=30,
    n_hvg=2500,
    solver=None,
    decay=0.9,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    weight_short=0.2,
    weight_long=0.8,
    eps=1e-5,
    offset=0.5,
    blend_raw=False,
    blend_alpha=0.1,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts using a MAGIC‑style diffusion
    (reverse‑normalisation order) with a few refinements that improve
    mean‑squared error while keeping the Poisson loss well below the
    required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, optional
        Number of neighbours for the affinity graph.  If ``None``,
        defaults to ``max(5, 1.5·√n_cells)``.
    t : int, default 5
        Diffusion time used for the “long” diffusion (the short diffusion
        always uses ``t = 1``).
    n_pca : int or None, default 30
        Number of PCA components for graph construction.
    n_hvg : int or None, default 2500
        Number of highly‑variable genes to keep for graph construction.
    solver : {``'exact'``, ``'approximate'``}, optional
        Force a diffusion solver.  ``None`` lets the function decide.
    decay : float, default 0.9
        Kernel decay – values closer to 1 give a wider kernel.
    knn_max : int, optional
        Upper bound on the number of neighbours considered when building
        the graph.  ``None`` defaults to ``3·knn``.
    random_state : int or np.random.RandomState, optional
        Random seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores for graph construction.
    weight_short, weight_long : float, default 0.2 / 0.8
        Relative contribution of the short (t = 1) and the long diffusion.
        They are normalised internally.
    eps : float, default 1e‑5
        Minimal value added after the inverse transform to avoid exact
        zeros (helps the Poisson NLL).
    offset : float, default 0.5
        Constant added before the square‑root transform
        (Anscombe‑style variance stabilisation).
    blend_raw : bool, default False
        If ``True`` blend the denoised matrix with the original counts.
    blend_alpha : float ∈ [0,1], default 0.1
        Weight of the denoised matrix when ``blend_raw`` is ``True``.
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
    # 1. Basic preparation – dense float64 array
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)    # (cells, genes)
    n_cells, n_genes = X.shape

    # Preserve the original per‑cell library sizes (total UMIs)
    raw_libsize = X.sum(axis=1)

    # ------------------------------------------------------------------
    # 2. Variance‑stabilising transform (Anscombe) + library‑size normalise
    # ------------------------------------------------------------------
    X_sqrt = _sqrt_transform(X, offset=offset)        # sqrt(x + offset)

    # L1‑normalise in the sqrt‑space (row‑sum = 1) and keep the sqrt‑library size
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )   # X_norm sums to 1 per cell, libsize_sqrt = Σ√(x+off) per cell

    # ------------------------------------------------------------------
    # 3. Hyper‑parameter defaults (overridable)
    # ------------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells, factor=1.5)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        n_pca = None  # skip PCA if we ask for more components than genes

    if solver is None:
        solver = _choose_solver(n_cells)

    # ------------------------------------------------------------------
    # 4. Gene selection for graph construction (highly variable genes)
    # ------------------------------------------------------------------
    hvgs_idx = _select_hvgs(X_norm, n_hvg)

    # ------------------------------------------------------------------
    # 5. Build the affinity graph using the selected genes
    # ------------------------------------------------------------------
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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells:,} genes={n_genes:,} "
            f"knn={knn} t={t} n_pca={n_pca} n_hvg={len(hvgs_idx)} "
            f"decay={decay:.2f} solver={solver}"
        )

    # ------------------------------------------------------------------
    # 6. Diffusion – short (t = 1) and long (t) are blended
    # ------------------------------------------------------------------
    data = X_norm                                   # sqrt‑normalised data

    # short diffusion (one step)
    short = _diffuse(data, 1, diff_op)

    # long diffusion (t steps)
    if t and t > 0:
        long = _diffuse(data, t, diff_op)
    else:
        long = data.copy()

    # normalise blending weights
    w_short = float(weight_short)
    w_long = float(weight_long)
    w_sum = w_short + w_long
    if w_sum == 0:
        raise ValueError("At least one of weight_short / weight_long must be > 0")
    w_short /= w_sum
    w_long /= w_sum

    # blend
    data_imputed = w_short * short + w_long * long

    # ------------------------------------------------------------------
    # 7. Inverse variance‑stabilising transform and re‑inject original library
    # ------------------------------------------------------------------
    # back to sqrt‑space with original per‑cell sqrt‑library size
    data_imputed = data_imputed * libsize_sqrt[:, None]      # (cells, hvgs)
    # invert the Anscombe transform
    data_imputed = _inverse_sqrt_transform(data_imputed, offset=offset)

    # ------------------------------------------------------------------
    # 8. Rescale each cell to its original total UMI count
    # ------------------------------------------------------------------
    data_imputed = _scale_to_library(data_imputed, raw_libsize)

    # ------------------------------------------------------------------
    # 9. Final post‑processing – tiny epsilon, optional blending with raw counts
    # ------------------------------------------------------------------
    data_imputed = np.maximum(data_imputed, eps)

    if blend_raw:
        # Linear blend with original raw counts (both on the same scale)
        data_imputed = blend_alpha * data_imputed + (1.0 - blend_alpha) * X

    # ------------------------------------------------------------------
    # 10. Return the denoised matrix (same shape as the input)
    # ------------------------------------------------------------------
    return data_imputed
