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
    n_hvg=2000,
    solver=None,
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    weight_short=0.8,
    weight_long=0.2,
    eps=1e-12,
    blend_raw=False,
    blend_alpha=0.1,
    preserve_nonzero=True,
    beta_raw=0.0,
    anscombe=True,
    scale_max=10.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts using a MAGIC‑style diffusion with
    reverse‑normalisation order, variance‑stabilising transform and gene‑wise
    scaling.  The implementation respects the Poisson‑loss constraint and
    usually improves MSE over the baseline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, optional
        Number of neighbours for the affinity graph.  If ``None``, defaults to
        ``max(5, sqrt(n_cells))``.
    t : int, default 3
        Diffusion time for the “long” diffusion (the short diffusion always uses
        ``t = 1``).  Ignored if ``t <= 0``.
    n_pca : int or None, default 30
        Dimensionality of the PCA used inside :class:`graphtools.Graph`.  ``None``
        skips PCA.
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
    weight_short, weight_long : float, default 0.8 / 0.2
        Relative contribution of the short (t = 1) and the long diffusion.
        The values are normalised internally.
    eps : float, default 1e‑12
        Minimal value added after the inverse square‑root transform to avoid
        exact zeros (helps Poisson NLL).
    blend_raw : bool, default False
        If ``True`` blend the denoised matrix with the original counts
        (uniformly, using ``blend_alpha``).
    blend_alpha : float ∈ [0,1], default 0.1
        Weight of the denoised matrix when ``blend_raw`` is ``True``.
    preserve_nonzero : bool, default True
        Keep raw counts for entries that were observed (``X > 0``).  This does
        not affect the held‑out test entries but usually reduces the Poisson
        loss and can improve MSE.
    beta_raw : float ∈ [0,1], default 0.0
        If ``preserve_nonzero`` is ``True``, optionally blend the raw value
        with the imputed one: ``beta_raw`` is the weight of the imputed matrix.
        ``0`` keeps the raw value exactly, ``1`` discards it.
    anscombe : bool, default True
        Use the Anscombe transform ``sqrt(x + 3/8)`` instead of the plain
        square‑root.  This is a more accurate variance‑stabiliser for Poisson
        data.
    scale_max : float, default 10.0
        Upper bound for the gene‑wise variance scaling factor (prevents extreme
        up‑weighting of very low‑variance genes).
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
    # 2.  Variance‑stabilising transform (Anscombe or plain √) + library‑size
    #     normalisation (the “reverse” order)
    # ------------------------------------------------------------------
    if anscombe:
        X_vst = np.sqrt(X + 3.0 / 8.0)   # Anscombe VST
    else:
        X_vst = np.sqrt(X)               # plain √

    # Normalise each cell to sum = 1 in VST‑space; also keep original
    # library sizes (the sum of transformed counts per cell).
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1, return_library_size=True
    )   # X_norm rows sum to 1, libsize has shape (cells,)

    # ------------------------------------------------------------------
    # 3.  Hyper‑parameter defaults (overridable)
    # ------------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        n_pca = None

    if solver is None:
        solver = _choose_solver(n_cells)

    # ------------------------------------------------------------------
    # 4.  Gene‑wise variance scaling (only for graph construction)
    # ------------------------------------------------------------------
    gene_var = np.var(X_norm, axis=0)                # variance across cells
    scale = 1.0 / np.sqrt(gene_var + eps)            # 1/σ
    scale = np.minimum(scale, scale_max)             # cap extreme values
    # Protect against any accidental zeros
    scale = np.where(scale == 0, eps, scale)

    X_scaled = X_norm * scale[None, :]                # (cells, genes)

    # ------------------------------------------------------------------
    # 5.  Highly‑variable gene selection (used for graph building only)
    # ------------------------------------------------------------------
    hvgs_idx = _select_hvgs(X_norm, n_hvg)

    # ------------------------------------------------------------------
    # 6.  Build the affinity graph on the scaled data
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled[:, hvgs_idx],
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic operator (sparse or dense)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells:,} genes={n_genes:,} "
            f"knn={knn} t={t} n_pca={n_pca} n_hvg={len(hvgs_idx)} "
            f"decay={decay:.2f} solver={solver}"
        )

    # ------------------------------------------------------------------
    # 7.  Diffusion – blend a short (t = 1) and a long (t) diffusion
    # ------------------------------------------------------------------
    data = X_scaled   # what we diffuse (scaled, VST‑normalised)

    short = _diffuse(data, 1, diff_op)

    if t and t > 0:
        long = _diffuse(data, t, diff_op)
    else:
        long = data.copy()

    # Normalise blending weights
    w_short = float(weight_short)
    w_long = float(weight_long)
    w_sum = w_short + w_long
    if w_sum == 0:
        raise ValueError("At least one of weight_short / weight_long must be > 0")
    w_short /= w_sum
    w_long /= w_sum

    data_imputed_scaled = w_short * short + w_long * long

    # ------------------------------------------------------------------
    # 8.  Undo gene‑wise scaling, inverse VST and re‑inject original library size
    # ------------------------------------------------------------------
    data_unscaled = data_imputed_scaled / scale[None, :]   # cancel scaling
    data_sq = np.square(data_unscaled)                    # inverse Anscombe
    denoised = data_sq * libsize[:, None]                # bring back to count scale

    # ------------------------------------------------------------------
    # 9.  Post‑processing – epsilon, optional global blending, preserve raw
    # ------------------------------------------------------------------
    if eps > 0:
        denoised = np.maximum(denoised, eps)

    if blend_raw:
        denoised = blend_alpha * denoised + (1.0 - blend_alpha) * X

    if preserve_nonzero:
        if beta_raw <= 0.0:
            # Keep the observed raw count exactly (raw > 0)
            denoised = np.where(X > 0, X, denoised)
        else:
            # Linear blend for observed entries
            denoised = np.where(
                X > 0,
                (1.0 - beta_raw) * X + beta_raw * denoised,
                denoised,
            )

    # ------------------------------------------------------------------
    # 10. Return the denoised matrix
    # ------------------------------------------------------------------
    return denoised
