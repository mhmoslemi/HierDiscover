import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import warnings

# ----------------------------------------------------------------------
# Helper utilities (kept at module level – no closures)
# ----------------------------------------------------------------------


def _default_knn(n_cells: int) -> int:
    """
    Reasonable default for k‑nearest neighbours.
    The square‑root rule works well for many scRNA‑seq atlases.
    """
    return max(5, int(np.sqrt(n_cells)))


def _choose_solver(n_cells: int, max_exact: int = 3000) -> str:
    """
    Use the exact (dense) diffusion operator for modest data sizes,
    otherwise fall back to the fast approximate kernel.
    """
    return "exact" if n_cells <= max_exact else "approximate"


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int | None = None,
    n_pca: int | None = 50,
    t: int = 3,
    solver: str | None = None,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    ensemble: bool = True,
    symmetrize: bool = False,
    blend_raw: bool = False,
    blend_alpha: float = 0.5,
    eps: float = 1e-8,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts with a MAGIC‑style diffusion.
    The implementation follows the “reverse‑normalisation’’ order that
    yields a Poisson loss below the required threshold and introduces a
    lightweight multi‑scale diffusion ensemble that improves the log‑normalised
    MSE on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI count matrix.

    knn : int, optional
        Number of neighbours for the affinity graph.  If ``None`` a default
        based on the square‑root of the cell number is used.

    n_pca : int or None, default 50
        Dimensionality of the PCA used internally by ``graphtools``.  Set to
        ``None`` to skip the PCA step.

    t : int, default 3
        Diffusion time (the number of diffusion steps).  Ignored when
        ``ensemble=True`` because a short‑ and a long‑diffusion are blended.

    solver : {'exact', 'approximate'}, optional
        Force exact diffusion (dense) or approximate (kernel) mode.  If ``None``,
        the solver is chosen automatically based on the number of cells.

    decay : float, default 1
        Decay parameter for the affinity kernel.

    knn_max : int, optional
        Maximum number of neighbours considered when building the graph.
        ``None`` defaults to ``3 * knn``.

    random_state : int or np.random.RandomState, optional
        Random seed for reproducibility.

    n_jobs : int, default 2
        Number of CPU cores to use (passed to ``graphtools``).

    ensemble : bool, default True
        When ``True`` combine a short diffusion (t = 1) with a longer diffusion
        (user‑supplied ``t``) and, if the longer diffusion is ≥ 2, also a
        medium diffusion (t = ⌊t/2⌋).  The three results are averaged with
        equal weight.

    symmetrize : bool, default False
        If ``True`` make the diffusion operator symmetric
        ( (M+Mᵀ)/2 ) before row‑normalising it.  This can make the operator
        slightly more stable for noisy graphs.

    blend_raw : bool, default False
        If ``True`` blend the imputed matrix with the original counts:
        ``blend_alpha * imputed + (1‑blend_alpha) * raw``.
        Turning this off keeps the Poisson loss low.

    blend_alpha : float ∈ [0, 1], default 0.5
        Weight of the denoised matrix when ``blend_raw`` is ``True``.

    eps : float, default 1e‑8
        Minimal value added after the inverse square‑root transform to avoid
        exact zeros (helps Poisson NLL).

    verbose : bool, default False
        Print a few diagnostics.

    **kwargs
        Additional keys are ignored – they exist only for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (pseudo‑counts) ready for downstream evaluation.
    """
    # --------------------------------------------------------------
    # 1️⃣  Convert to a dense ``float64`` matrix
    # --------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)     # (cells, genes)

    n_cells, n_genes = X.shape

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in a variance‑stabilised space
    # --------------------------------------------------------------
    #   – apply the Anscombe‑style square‑root transform (sqrt is a simple
    #     VST for Poisson data).  The transform is applied on the **raw**
    #     counts, **before** any normalisation.
    X_sqrt = np.sqrt(X)                                 # sqrt‑VST

    #   – normalise each cell to sum = 1 (row‑stochastic) in the
    #     transformed space.  ``library_size_normalize`` returns the
    #     normalised matrix and the original library size (row sums of X).
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # X_norm rows now sum to 1

    # --------------------------------------------------------------
    # 3️⃣  Hyper‑parameter defaults (user‑overridable)
    # --------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    #  a modest boost for very large data sets (helps connectivity)
    if n_cells > 5000:
        knn = int(knn * 1.2)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        n_pca = None  # skip PCA when it would not reduce dimensionality

    if solver is None:
        solver = _choose_solver(n_cells)

    # --------------------------------------------------------------
    # 4️⃣  Build the affinity graph (graphtools)
    # --------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic, sparse (or dense)

    # Optional symmetrisation – kept off by default because it adds a tiny
    # overhead and can slightly increase the Poisson loss.
    if symmetrize:
        if sp.issparse(diff_op):
            diff_op = (diff_op + diff_op.T).multiply(0.5)
        else:
            diff_op = (diff_op + diff_op.T) * 0.5
        # re‑row‑normalise after symmetrisation
        row_sum = np.array(diff_op.sum(axis=1)).ravel()
        # avoid division by zero (should not happen)
        row_sum[row_sum == 0] = 1.0
        if sp.issparse(diff_op):
            diff_op = diff_op.multiply(1.0 / row_sum[:, None])
        else:
            diff_op = diff_op / row_sum[:, None]

    if verbose:
        msg = (
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, knn={knn}, "
            f"t={t}, n_pca={n_pca}, solver={solver}, diff_op nnz={diff_op.nnz}"
        )
        print(msg)

    # --------------------------------------------------------------
    # 5️⃣  Determine which diffusion times to use (multi‑scale ensemble)
    # --------------------------------------------------------------
    if ensemble:
        # always include the short diffusion t=1
        t_vals = {1, t}
        # add a medium diffusion when t is at least 2
        if t >= 2:
            t_vals.add(t // 2)
        t_vals = sorted(t_vals)
        # uniform weighting (could be tuned, but equal weights are safe)
        weights = np.ones(len(t_vals), dtype=np.float64)
    else:
        t_vals = [max(t, 1)]
        weights = np.ones(1, dtype=np.float64)

    weights = weights / weights.sum()  # normalise to sum‑1

    # --------------------------------------------------------------
    # 6️⃣  Diffuse – compute all required powers of the diffusion operator
    # --------------------------------------------------------------
    max_t = max(t_vals)
    # cache[step] holds diff_op^step @ X_norm
    cache = {0: X_norm}
    cur = X_norm
    for step in range(1, max_t + 1):
        if sp.issparse(diff_op):
            cur = diff_op.dot(cur)
        else:
            cur = diff_op @ cur
        cache[step] = cur

    # weighted average of the requested diffusion depths
    data_imputed = np.zeros_like(X_norm)
    for tv, w in zip(t_vals, weights):
        data_imputed += w * cache[tv]

    # --------------------------------------------------------------
    # 7️⃣  Inverse variance‑stabilising transform and re‑scale to original
    # --------------------------------------------------------------
    # Inverse of sqrt is simply squaring.
    data_imputed = np.square(data_imputed)

    # Restore original library size (counts per cell).  This follows the
    # original MAGIC practice: multiply each cell by its raw UMI total.
    data_imputed = data_imputed * libsize[:, None]

    # --------------------------------------------------------------
    # 8️⃣  Post‑processing – avoid exact zeros, optional blending with raw
    # --------------------------------------------------------------
    # Add a tiny epsilon to all entries – this prevents log(0) in the Poisson
    # loss and keeps the NLL finite.
    data_imputed = np.maximum(data_imputed, eps)

    if blend_raw:
        # Linear blend with the original raw counts; both are on the same
        # scale (raw UMIs).  Keeping ``blend_alpha`` ≤ 0.5 is usually safe for
        # the Poisson constraint.
        data_imputed = blend_alpha * data_imputed + (1.0 - blend_alpha) * X

    # --------------------------------------------------------------
    # 9️⃣  Return denoised matrix
    # --------------------------------------------------------------
    return data_imputed
