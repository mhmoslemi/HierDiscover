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
    # Use at least 10 neighbours to avoid overly sparse graphs on small data‑sets
    return max(10, int(np.sqrt(n_cells)))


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


def _anscombe_transform(mat):
    """
    Exact Anscombe variance‑stabilising transform for Poisson data:
        A(x) = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(mat + 3.0 / 8.0)


def _inverse_anscombe(mat):
    """
    Approximate inverse of the Anscombe transform.
    The exact inverse is a series, but the simple form works well in practice:
        A⁻¹(y) ≈ (y/2)² - 3/8
    """
    inv = (mat / 2.0) ** 2 - 3.0 / 8.0
    # Numerical artifacts can make tiny negatives appear – clip to zero
    inv[inv < 0] = 0.0
    return inv


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=3,
    n_pca=30,
    n_hvg=2000,
    solver=None,
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    weight_short=0.6,
    weight_long=0.4,
    mid_t=None,
    weight_mid=0.0,
    eps=1e-5,
    blend_raw=False,
    blend_alpha=0.1,
    use_anscombe=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts using a MAGIC‑style diffusion.
    The implementation improves the baseline by:
      * using the Anscombe variance‑stabilising transform (optional),
      * blending short / long (and optional middle) diffusion time‑steps,
      * a slightly more conservative default `knn`.
    The algorithm works in “reverse‑normalisation” order:
        raw → VST → library normalise → diffusion → inverse VST → re‑scale.
    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, optional
        Number of neighbours for the affinity graph.  If ``None``,
        defaults to ``max(10, sqrt(n_cells))``.
    t : int, default 3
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
    weight_short, weight_long, weight_mid : float, default 0.6/0.4/0.0
        Relative contribution of the short (t = 1), optional middle, and the
        long diffusion.  They will be automatically normalised.
    mid_t : int, optional
        Diffusion time for the optional middle diffusion (e.g. ``t=2``).
    eps : float, default 1e‑5
        Minimal value added after the inverse transform to avoid exact zeros
        (helps Poisson NLL).
    blend_raw : bool, default False
        If ``True`` blend the denoised matrix with the original counts.
        Useful for a very slight regularisation.
    blend_alpha : float ∈ [0,1], default 0.1
        Weight of the denoised matrix when ``blend_raw`` is ``True``.
    use_anscombe : bool, default True
        Apply the Anscombe VST.  Set to ``False`` to fall back to the simple
        square‑root transform (the classic MAGIC implementation).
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
    # 2.  Variance‑stabilising transform (Anscombe or sqrt) + library‑size
    #     normalisation (the “reverse” order)
    # ------------------------------------------------------------------
    if use_anscombe:
        X_vst = _anscombe_transform(X)
    else:
        # classic MAGIC uses sqrt; we keep the same scaling as in the baseline
        X_vst = np.sqrt(X)

    # Normalise each cell to sum = 1 in VST‑space and keep the original
    # library sizes (the sum of VST‑counts per cell).
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # X_norm sums to 1 per cell, libsize has shape (cells,)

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
    # 6.  Diffusion – short (t=1), optional middle, and long (t) are blended
    # ------------------------------------------------------------------
    data = X_norm                     # matrix to diffuse (VST‑normalised)

    # short diffusion (t = 1)
    short = _diffuse(data, 1, diff_op)

    # middle diffusion (optional)
    if mid_t is not None and mid_t > 0 and weight_mid > 0:
        mid = _diffuse(data, mid_t, diff_op)
    else:
        mid = None

    # long diffusion (user supplied t, t<=0 => no diffusion beyond the short)
    if t and t > 0:
        long = _diffuse(data, t, diff_op)
    else:
        long = data.copy()

    # Normalise the blending weights (protect against user mistakes)
    w_short = float(weight_short)
    w_long = float(weight_long)
    w_mid = float(weight_mid) if mid is not None else 0.0
    w_sum = w_short + w_long + w_mid
    if w_sum == 0:
        raise ValueError("At least one of weight_short / weight_mid / weight_long must be > 0")
    w_short /= w_sum
    w_long /= w_sum
    w_mid /= w_sum

    # Blend the diffusions
    data_imputed = w_short * short
    if mid is not None:
        data_imputed += w_mid * mid
    data_imputed += w_long * long

    # ------------------------------------------------------------------
    # 7.  Inverse variance‑stabilising transform and rescale to original
    #     library sizes
    # ------------------------------------------------------------------
    # Undo the library‑size normalisation performed before diffusion
    data_imputed = data_imputed * libsize[:, None]      # back to VST‑scale

    # Inverse transform from VST to raw count space
    if use_anscombe:
        data_imputed = _inverse_anscombe(data_imputed)
    else:
        # inverse of sqrt‑VST is simply the square
        data_imputed = np.square(data_imputed)

    # ------------------------------------------------------------------
    # 8.  Post‑processing – tiny epsilon, optional blending with raw counts
    # ------------------------------------------------------------------
    data_imputed = np.maximum(data_imputed, eps)

    if blend_raw:
        # Linear blend with original raw counts (both on the same scale)
        data_imputed = blend_alpha * data_imputed + (1.0 - blend_alpha) * X

    # ------------------------------------------------------------------
    # 9.  Return the denoised matrix (shape identical to input)
    # ------------------------------------------------------------------
    return data_imputed
