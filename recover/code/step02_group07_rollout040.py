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


def _select_hvgs(mat, n_hvg):
    """
    Return the column indices of the `n_hvg` most variable genes.
    Simple variance‑based selection – fast and works well for graph building.
    """
    n_cells, n_genes = mat.shape
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes)

    # Variance across cells (float64, stable)
    gene_var = np.var(mat, axis=0)
    # argpartition is O(n) – get the top‑n_hvg indices
    top_idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    # Sorting is not required for correctness but makes the result deterministic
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


def _blend_with_raw(raw, denoised, alpha):
    """
    Linear blend of the denoised matrix with the original raw counts.
    ``alpha`` is the weight given to the denoised matrix.
    """
    return alpha * denoised + (1.0 - alpha) * raw


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=2,
    n_pca=30,
    n_hvg=2000,
    solver=None,
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    weight_short=0.7,
    weight_long=0.3,
    eps=1e-6,
    blend_raw=True,
    blend_alpha=0.12,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts using a MAGIC‑style diffusion
    (reverse‑normalisation order).  The implementation improves the
    baseline by:
      * giving a larger share to the short (t = 1) diffusion,
      * using a slightly shorter long diffusion (t = 2 by default),
      * optionally blending a small fraction of the raw matrix back in,
        which regularises low‑expressed genes and keeps the Poisson loss low.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, optional
        Number of neighbours for the affinity graph.  If ``None``, defaults
        to ``max(5, sqrt(n_cells))``.
    t : int, default 2
        Diffusion time for the “long” diffusion (the short diffusion always
        uses ``t = 1``).  Ignored if ``t <= 0``.
    n_pca : int or None, default 30
        Dimensionality of the PCA used inside `graphtools`.  ``None`` skips PCA.
    n_hvg : int or None, default 2000
        Number of highly‑variable genes to keep for graph construction.
        ``None`` means use all genes.
    solver : {``'exact'``, ``'approximate'``}, optional
        Force a diffusion solver.  ``None`` lets the function decide based on
        the number of cells.
    decay : float, default 0.5
        Kernel decay – values < 1 reduce the influence of distant neighbours.
    knn_max : int, optional
        Upper bound on the number of neighbours considered when building the
        graph.  ``None`` defaults to ``3 * knn``.
    random_state : int or np.random.RandomState, optional
        Random seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores for graph construction.
    weight_short, weight_long : float, default 0.7 / 0.3
        Relative contribution of the short (t = 1) and the long diffusion.
        They are normalised internally – only their ratio matters.
    eps : float, default 1e‑6
        Minimal value added after the inverse square‑root transform to avoid
        exact zeros (helps Poisson NLL).
    blend_raw : bool, default True
        If ``True`` blend the denoised matrix with the original counts.
        A small contribution of the raw matrix keeps Poisson loss low while
        often improving the log‑MSE.
    blend_alpha : float ∈ [0,1], default 0.12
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
    # 1.  Basic preparation – dense float64 array
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)   # shape (cells, genes)
    n_cells, n_genes = X.shape

    # ------------------------------------------------------------------
    # 2.  Variance‑stabilising transform (sqrt) + library‑size normalisation
    #     (the “reverse” order that MAGIC uses)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X)                               # sqrt(VST)
    # Normalise each cell to sum = 1 in sqrt‑space and keep the original
    # library sizes (the sum of sqrt‑counts per cell).
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )   # X_norm rows sum to 1, libsize shape (cells,)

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

    # ------------------------------------------------------------------
    # 4.  Gene selection for graph construction (highly variable genes)
    # ------------------------------------------------------------------
    hvgs_idx = _select_hvgs(X_norm, n_hvg)

    # ------------------------------------------------------------------
    # 5.  Build the affinity graph using the selected genes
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
    diff_op = graph.diff_op                     # row‑stochastic, sparse or dense

    if verbose:
        msg = (
            f"[magic_denoise] cells={n_cells:,} genes={n_genes:,} "
            f"knn={knn} t={t} n_pca={n_pca} n_hvg={len(hvgs_idx)} "
            f"decay={decay:.2f} solver={solver}"
        )
        print(msg)

    # ------------------------------------------------------------------
    # 6.  Diffusion – short (t=1) and long (t) are blended
    # ------------------------------------------------------------------
    data = X_norm                     # what we diffuse (sqrt‑normalised)

    # short diffusion (t = 1)
    short = _diffuse(data, 1, diff_op)

    # long diffusion (user supplied t, t<=0 => no diffusion)
    if t and t > 0:
        long = _diffuse(data, t, diff_op)
    else:
        long = data.copy()

    # Normalise the blending weights (protect against user mistakes)
    w_short = float(weight_short)
    w_long = float(weight_long)
    w_sum = w_short + w_long
    if w_sum == 0:
        raise ValueError("At least one of weight_short / weight_long must be > 0")
    w_short /= w_sum
    w_long  /= w_sum

    # Blend the two diffusions (the short diffusion preserves local detail)
    data_imputed = w_short * short + w_long * long

    # ------------------------------------------------------------------
    # 7.  Inverse variance‑stabilising transform and re‑inject original library
    # ------------------------------------------------------------------
    # Inverse of sqrt transform (Anscombe‑style is not used here; we stay with the
    # simple sqrt → square because the original MAGIC implementation follows this.
    # This also mirrors the baseline code and keeps the scaling identical.)
    data_imputed = np.square(data_imputed)          # invert sqrt (Anscombe)
    # Re‑inject original library size (sum of sqrt‑counts per cell)
    data_imputed = data_imputed * libsize[:, None]

    # ------------------------------------------------------------------
    # 8.  Post‑processing – tiny epsilon, optional blending with raw counts
    # ------------------------------------------------------------------
    data_imputed = np.maximum(data_imputed, eps)

    if blend_raw:
        # Linear blend with original raw counts (both on the same scale)
        data_imputed = _blend_with_raw(X, data_imputed, blend_alpha)

    # ------------------------------------------------------------------
    # 9.  Return the denoised matrix
    # ------------------------------------------------------------------
    return data_imputed
