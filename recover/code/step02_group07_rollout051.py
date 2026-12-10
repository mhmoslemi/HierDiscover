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


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=3,
    n_pca=30,
    n_hvg=1500,
    solver=None,
    decay=0.4,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    weight_short=0.2,
    weight_long=0.8,
    eps=1e-5,
    blend_raw=False,
    blend_alpha=0.05,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts using a MAGIC‑style diffusion
    (reverse‑normalisation order) with a few enhancements:
      * Anscombe VST (sqrt(count + 3/8))
      * Heavier long‑range diffusion (weight_long = 0.8)
      * Optional light blending with the raw matrix.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, n_hvg, solver, decay, knn_max, random_state, n_jobs
        Same meaning as in the original implementation; defaults are
        tuned for PBMC data.
    weight_short, weight_long : float, default 0.2 / 0.8
        Relative contribution of the short (t = 1) and the long diffusion.
        They are automatically normalised to sum to 1.
    eps : float, default 1e‑5
        Minimal value added after inverse transformation to avoid exact zeros.
    blend_raw : bool, default False
        If ``True`` blend the denoised matrix with the original counts.
        A tiny blend (default 0.05) helps keep true‑zero entries near zero.
    blend_alpha : float in [0,1], default 0.05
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
    # --------------------------------------------------------------
    # 1.  Load data & basic shapes
    # --------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X.shape

    # --------------------------------------------------------------
    # 2.  Anscombe variance‑stabilising transform + library‑size normalise
    # --------------------------------------------------------------
    #   A(x) = sqrt(x + 3/8)   (the factor 2 of the classic form is omitted
    #   because we later re‑scale rows to sum to 1)
    X_ans = np.sqrt(X + 3.0 / 8.0)

    # Normalise each cell to unit sum in the transformed space.
    #   libsize_sqrt = Σ_i sqrt(x_i + 3/8)  for each cell i.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_ans, rescale=1, return_library_size=True
    )   # X_norm rows sum to 1, libsize_sqrt shape (cells,)

    # --------------------------------------------------------------
    # 3.  Hyper‑parameter defaults (override‑friendly)
    # --------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        n_pca = None

    if solver is None:
        solver = _choose_solver(n_cells)

    # --------------------------------------------------------------
    # 4.  Gene selection for graph construction (highly‑variable genes)
    # --------------------------------------------------------------
    hvgs_idx = _select_hvgs(X_norm, n_hvg)

    # --------------------------------------------------------------
    # 5.  Build the affinity graph on the selected genes
    # --------------------------------------------------------------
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
    diff_op = graph.diff_op                     # row‑stochastic matrix (sparse or dense)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells:,} genes={n_genes:,} "
            f"knn={knn} t={t} n_pca={n_pca} n_hvg={len(hvgs_idx)} "
            f"decay={decay:.2f} solver={solver}"
        )

    # --------------------------------------------------------------
    # 6.  Diffusion – short (t=1) and long (t) diffusions blended together
    # --------------------------------------------------------------
    data = X_norm                               # what we diffuse (sqrt‑normalised)

    short = _diffuse(data, 1, diff_op)         # t = 1
    if t and t > 0:
        long = _diffuse(data, t, diff_op)     # user‑defined long diffusion
    else:
        long = data.copy()

    # Normalise blending weights (protect against user error)
    w_short = float(weight_short)
    w_long = float(weight_long)
    w_sum = w_short + w_long
    if w_sum == 0:
        raise ValueError("At least one of weight_short / weight_long must be > 0")
    w_short /= w_sum
    w_long /= w_sum

    data_imputed = w_short * short + w_long * long

    # --------------------------------------------------------------
    # 7.  Inverse VST & rescale to the original library size
    # --------------------------------------------------------------
    # Undo the per‑cell normalisation performed in step 2
    sqrt_est = data_imputed * libsize_sqrt[:, None]
    # Inverse Anscombe (remove the +3/8 offset)
    counts_est = np.square(sqrt_est) - 3.0 / 8.0
    counts_est = np.maximum(counts_est, 0.0)   # prevent negative numbers

    # Optionally bring each cell back to its original total UMI count.
    # This does not affect the downstream per‑cell normalisation used for MSE,
    # but it keeps the overall scale realistic and can modestly help Poisson NLL.
    orig_libsize = X.sum(axis=1)               # original total UMIs per cell
    sum_counts_est = counts_est.sum(axis=1)
    scale_factor = np.ones_like(orig_libsize)
    positive = sum_counts_est > 0
    scale_factor[positive] = orig_libsize[positive] / sum_counts_est[positive]
    counts_est = counts_est * scale_factor[:, None]

    # --------------------------------------------------------------
    # 8.  Optional blending with raw counts (helps keep true zeros)
    # --------------------------------------------------------------
    if blend_raw:
        # Linear blend –  (1‑α)·raw  +  α·denoised
        counts_est = blend_alpha * counts_est + (1.0 - blend_alpha) * X

    # --------------------------------------------------------------
    # 9.  Final epsilon guard and return
    # --------------------------------------------------------------
    counts_est = np.maximum(counts_est, eps)

    # Cast to float32 to keep memory footprint reasonable (evaluation works with float64 too)
    return counts_est.astype(np.float32)
