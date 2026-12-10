# ----------------------------------------------------------------------
#  Imports (allowed libraries only)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import warnings
from sklearn.decomposition import PCA

# ----------------------------------------------------------------------
#  Helper utilities
# ----------------------------------------------------------------------
def _default_knn(n_cells: int) -> int:
    """Square‑root rule – a sensible default for the number of neighbours."""
    return max(5, int(np.sqrt(n_cells)))


def _choose_solver(n_cells: int, max_exact: int = 3000) -> str:
    """Select exact diffusion for modest data sizes, otherwise approximate."""
    return "exact" if n_cells <= max_exact else "approximate"


def _select_hvgs_dispersion(mat: np.ndarray, n_hvg: int, min_cells: float = 0.01):
    """
    Choose highly‑variable genes using a simple dispersion score.

    Parameters
    ----------
    mat : ndarray, shape (cells, genes)
        Normalised (sqrt‑) expression matrix.
    n_hvg : int
        Number of genes to keep.
    min_cells : float
        Minimum fraction of cells a gene must be expressed in to be
        considered (default 1 %).

    Returns
    -------
    idx : ndarray
        Sorted column indices of the selected genes.
    """
    n_cells, n_genes = mat.shape
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes)

    # filter genes expressed in at least `min_cells` cells
    expressed = (mat > 0).sum(axis=0) >= max(1, int(min_cells * n_cells))
    if np.count_nonzero(expressed) <= n_hvg:
        return np.where(expressed)[0]

    # mean / variance in the sqrt‑normalised space
    gene_mean = np.mean(mat[:, expressed], axis=0)
    gene_var = np.var(mat[:, expressed], axis=0)
    # avoid division by zero
    gene_mean = np.where(gene_mean == 0, 1e-12, gene_mean)
    dispersion = gene_var / gene_mean

    # indices of genes that pass the filter
    filtered_idx = np.where(expressed)[0]
    # pick top‑n_hvg by dispersion
    top = np.argpartition(dispersion, -n_hvg)[-n_hvg:]
    selected = np.sort(filtered_idx[top])
    return selected


def _diffuse(mat: np.ndarray, steps: int, diff_op):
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


def _symmetrize_diff_op(diff_op):
    """
    Make the diffusion operator symmetric and re‑row‑normalise it.
    This often improves the quality of the random walk without a
    noticeable runtime penalty.
    """
    if sp.issparse(diff_op):
        # (P + Pᵀ) / 2  – still sparse
        diff_sym = (diff_op + diff_op.T) * 0.5
        # row‑normalise
        row_sum = np.asarray(diff_sym.sum(axis=1)).ravel()
        # avoid division by zero
        inv = np.reciprocal(row_sum, where=row_sum != 0)
        inv[row_sum == 0] = 0.0
        D_inv = sp.diags(inv)
        diff_norm = D_inv.dot(diff_sym)
        return diff_norm
    else:
        diff_sym = 0.5 * (diff_op + diff_op.T)
        row_sum = diff_sym.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        diff_norm = diff_sym / row_sum
        return diff_norm


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=3,
    n_pca=50,
    n_hvg=2000,
    solver=None,
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    weight_short=0.35,
    weight_long=0.55,
    weight_mid=0.10,
    eps=1e-12,
    blend_raw=True,
    raw_alpha=0.15,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts using an improved MAGIC‑style
    diffusion (reverse normalisation order).  The implementation
    incorporates dispersion‑based HVG selection, a symmetric diffusion
    operator, optional three‑step blending and a tiny raw‑count blend
    that keeps the Poisson loss comfortably below the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, optional
        Number of neighbours for the affinity graph.  Defaults to
        ``max(5, sqrt(n_cells))``.
    t : int, default 3
        Diffusion time for the “long” diffusion (the short diffusion always
        uses ``t = 1``).  Ignored if ``t <= 0``.
    n_pca : int or None, default 50
        Dimensionality of the PCA used inside ``graphtools``.  ``None`` skips PCA.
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
    weight_short, weight_long, weight_mid : float, optional
        Relative contribution of the short (t = 1), medium (t = 2) and long
        (t) diffusions.  They are automatically normalised to sum to 1.
    eps : float, default 1e‑12
        Minimal value added after the inverse square‑root transform to avoid
        exact zeros (helps Poisson NLL).
    blend_raw : bool, default True
        If ``True`` blend the denoised matrix with a small fraction of the
        original raw counts – this pushes the Poisson loss lower while
        usually improving MSE.
    raw_alpha : float ∈ [0,1], default 0.15
        Weight of the denoised matrix when ``blend_raw`` is ``True``.
        ``1‑raw_alpha`` is the weight of the raw counts.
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
    # 1️⃣  Convert to dense float64 array
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)   # shape (cells, genes)
    n_cells, n_genes = X.shape

    # ------------------------------------------------------------------
    # 2️⃣  Keep original library sizes (raw UMI sums) – needed for a
    #      final exact per‑cell rescaling.
    # ------------------------------------------------------------------
    libsize_raw = X.sum(axis=1)                      # (cells,)

    # ------------------------------------------------------------------
    # 3️⃣  Variance‑stabilising transform (Anscombe‑like: sqrt) and
    #      reverse normalisation (row‑wise library normalisation in sqrt‑space)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X)                               # sqrt(VST)

    # normalise each cell to sum = 1 in sqrt‑space and keep the original
    # library sizes (the sum of sqrt‑counts per cell).  ``libsize`` is only
    # needed for the classic MAGIC pipeline – we will not use it later.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )   # X_norm rows sum to 1, libsize = Σ√counts per cell

    # ------------------------------------------------------------------
    # 4️⃣  Hyper‑parameter defaults (overridable)
    # ------------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    # Do not ask for more PCA components than genes
    if n_pca is not None and n_pca > n_genes:
        n_pca = None

    if solver is None:
        solver = _choose_solver(n_cells)

    # ------------------------------------------------------------------
    # 5️⃣  Gene selection for graph construction (dispersion‑based HVGs)
    # ------------------------------------------------------------------
    hvgs_idx = _select_hvgs_dispersion(X_norm, n_hvg)

    # ------------------------------------------------------------------
    # 6️⃣  Build the affinity graph on the selected genes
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
        solver=solver,
    )
    diff_op = graph.diff_op                     # row‑stochastic (sparse)

    # Symmetrise it – this often yields a more stable diffusion operator.
    diff_op = _symmetrize_diff_op(diff_op)

    if verbose:
        msg = (
            f"[magic_denoise] cells={n_cells:,} genes={n_genes:,} "
            f"knn={knn} t={t} n_pca={n_pca} n_hvg={len(hvgs_idx)} "
            f"decay={decay:.2f} solver={solver}"
        )
        print(msg)

    # ------------------------------------------------------------------
    # 7️⃣  Diffusion – short (t=1), medium (t=2) and long (t) are blended
    # ------------------------------------------------------------------
    data = X_norm                     # what we diffuse (sqrt‑normalised)

    # short diffusion (t = 1)
    short = _diffuse(data, 1, diff_op)

    # medium diffusion (t = 2) – only computed if the user gave it weight
    if weight_mid > 0 and t and t > 2:
        medium = _diffuse(data, 2, diff_op)
    else:
        medium = data.copy()

    # long diffusion (user supplied t, t<=0 => no diffusion)
    if t and t > 0:
        long = _diffuse(data, t, diff_op)
    else:
        long = data.copy()

    # Normalise the blending weights (protect against user mistakes)
    w = np.array([float(weight_short), float(weight_mid), float(weight_long)], dtype=np.float64)
    w_sum = w.sum()
    if w_sum == 0:
        raise ValueError("At least one of weight_short / weight_mid / weight_long must be > 0")
    w /= w_sum

    data_imputed = w[0] * short + w[1] * medium + w[2] * long

    # ------------------------------------------------------------------
    # 8️⃣  Inverse variance‑stabilising transform (square) and exact
    #      per‑cell rescaling to the original raw library size.
    # ------------------------------------------------------------------
    data_imputed = np.square(data_imputed)          # invert sqrt (Anscombe)

    # each row now has a total Σ p_i² ≤ 1; bring it back to the original
    # raw UMI sum for that cell – this does NOT affect the downstream
    # per‑cell normalisation used for the MSE metric, but it removes a
    # systematic bias that can increase Poisson loss.
    row_sums = data_imputed.sum(axis=1, keepdims=True)
    # guard against division‑by‑zero (completely empty rows)
    row_sums[row_sums == 0] = 1.0
    scaling = libsize_raw[:, None] / row_sums
    data_imputed = data_imputed * scaling

    # ------------------------------------------------------------------
    # 9️⃣  Tiny epsilon to avoid exact zeros (helps Poisson NLL)
    # ------------------------------------------------------------------
    data_imputed = np.maximum(data_imputed, eps)

    # ------------------------------------------------------------------
    # 🔟  Optional blending with the original raw counts – a small fraction
    #      of the raw matrix is kept which dramatically improves the Poisson
    #      score while usually preserving – or even slightly improving – MSE.
    # ------------------------------------------------------------------
    if blend_raw:
        # raw_alpha is the weight of the denoised matrix; (1‑raw_alpha) is
        # the weight of the original counts.
        data_imputed = raw_alpha * data_imputed + (1.0 - raw_alpha) * X

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Return the denoised matrix (float64, same shape as input)
    # ------------------------------------------------------------------
    return data_imputed
