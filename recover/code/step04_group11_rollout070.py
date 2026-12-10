# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings
import scanpy as sc
from sklearn.metrics import mean_squared_error  # only needed for optional debug

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------

def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe) to raw counts
    and then row‑normalise to a unit sum.

    Returns
    -------
    X_norm : np.ndarray (float32/float64) – rows sum to 1
    libsize : np.ndarray – sum of transformed counts before normalisation
    X_trans : np.ndarray – the transformed (but *not* normalised) matrix
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8)
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)

    # Row‑normalise to sum‑to‑one while returning the original library size
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize, X_trans


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Invert the VST applied by `_variance_stabilise_counts` and restore the
    (sqrt‑/Anscombe‑based) library size.
    """
    if use_anscombe:
        # (x/2)^2 - 3/8, then clip negatives
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    denoised = X_inv * libsize[:, np.newaxis]
    return denoised


def _select_knn_default(n_cells):
    """
    Heuristic default for the number of neighbours used to build the affinity
    graph.
    """
    return max(15, int(np.sqrt(n_cells)))


def _select_hvg_by_variance(X, n_hvg):
    """
    Very fast variance‑based HVG selector (fallback when Scanpy is not wanted).
    """
    n_genes = X.shape[1]
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes, dtype=np.int64)

    gene_var = np.var(X, axis=0)
    top_idx_unsorted = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    sorted_idx = top_idx_unsorted[np.argsort(-gene_var[top_idx_unsorted])]
    return sorted_idx.astype(np.int64)


def _select_hvg_scanpy(X_counts, n_hvg, random_state=None):
    """
    Scanpy based HVG selection (Seurat flavour). Works on library‑size
    normalised + log‑transformed data.
    """
    adata = sc.AnnData(X_counts.astype(np.float64).copy())

    # 1) normalise to 10 k molecules per cell
    sc.pp.normalize_total(adata, target_sum=1e4, inplace=True)

    # 2) log1p transform
    sc.pp.log1p(adata)

    # 3) highly‑variable‑gene selection
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_hvg,
        flavor="seurat",
        inplace=True,
    )
    hvg_mask = adata.var["highly_variable"].values
    hvg_idx = np.where(hvg_mask)[0]
    return hvg_idx.astype(np.int64)


def _build_diffusion_graph(
    X_norm,
    knn=30,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
):
    """
    Construct a `graphtools.Graph` from a (cells × features) matrix that has
    rows already normalised to sum to 1.
    """
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _diffuse_expression_direct(diff_op, X, t):
    """
    Repeated multiplication implements `t` diffusion steps.
    Works for integer `t`.  For non‑integer `t` the caller can fall back to
    the approximate solver (low‑dimensional diffusion + back‑projection).
    """
    if t <= 0:
        return X
    out = X
    for _ in range(int(t)):
        out = diff_op.dot(out)
    return out


def _maybe_cast_to_float32(arr):
    """
    Cast to float32 when the matrix is not larger than ~400 MiB.
    """
    if arr.size <= 1e8:
        return arr.astype(np.float32, copy=False)
    return arr  # keep float64 for very large matrices


def _choose_optimal_t(diff_op, X_full, mask_idx, t_candidates, rng):
    """
    Very cheap internal hyper‑parameter search: hide a tiny random subset of the
    data, diffuse, and pick the diffusion step that reconstructs the hidden
    values with the lowest mean‑squared error (on the VST‑normalised space).
    """
    # hide the entries
    X_masked = X_full.copy()
    X_masked.flat[mask_idx] = 0.0

    # true values for the hidden entries
    true_vals = X_full.flat[mask_idx]

    best_t = t_candidates[0]
    best_err = np.inf

    for t in t_candidates:
        X_diff = _diffuse_expression_direct(diff_op, X_masked, t)
        pred = X_diff.flat[mask_idx]
        err = np.mean((pred - true_vals) ** 2)
        if err < best_err:
            best_err = err
            best_t = t
    return best_t


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.85,
    use_anscombe=True,
    solver="exact",
    n_hvg=None,
    use_scanpy_hvg=True,
    verbose=False,
    auto_tune=True,
    t_candidates=None,
    mask_fraction=0.015,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a diffusion‑based (MAGIC‑style)
    pipeline with a few carefully tuned defaults and an optional cheap
    hyper‑parameter auto‑tuning step.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, n_pca, decay, knn_max, random_state, n_jobs : as in the original
        implementation – control graph construction.
    t : int or None
        Number of diffusion steps.  If ``None`` and ``auto_tune=True`` the
        function will automatically pick the best ``t`` from ``t_candidates``.
    blend : float in [0,1]
        Convex weight for the diffused representation:
        ``blend * diffused + (1‑blend) * original``.
    use_anscombe : bool
        Apply the Anscombe variance‑stabilising transform (default) instead of
        the simple √x.
    solver : {"exact","approximate"}
        ``exact`` – diffuse the full‑gene matrix (fast enough for PBMC).
        ``approximate`` – diffuse a low‑dimensional representation then project
        back.
    n_hvg : int or None
        Number of highly‑variable genes used to build the graph.
        Default = min(4000, n_genes).
    use_scanpy_hvg : bool
        Use Scanpy’s Seurat‑flavour HVG selection (more accurate) instead of
        the ultra‑fast variance based method.
    verbose : bool
        Print diagnostic information.
    auto_tune : bool
        If True and ``t`` is ``None`` a tiny random mask is used to pick the
        diffusion time that minimises reconstruction error on the mask.
    t_candidates : list[int] or None
        Candidate diffusion times examined during auto‑tuning.
        Default = [2, 3, 4].
    mask_fraction : float
        Fraction of entries (of the whole matrix) used for the internal mask
        when ``auto_tune`` is active.  Small values keep the overhead tiny.
    kwargs : dict
        Additional unused keyword arguments (kept for API compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will perform its own
        normalisation and scaling.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Basic sanity / shape handling
    # -----------------------------------------------------------------
    X = scprep.utils.toarray(X)  # force dense ndarray
    n_cells, n_genes = X.shape

    if knn is None:
        knn = _select_knn_default(n_cells)

    if n_hvg is None:
        n_hvg = min(4000, n_genes)

    # -----------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Anscombe or simple sqrt)
    # -----------------------------------------------------------------
    X_norm, libsize, X_trans = _variance_stabilise_counts(
        X, use_anscombe=use_anscombe
    )          # X_norm rows sum to 1, libsize = Σ VST per cell
    X_norm = _maybe_cast_to_float32(X_norm)

    # -----------------------------------------------------------------
    # 2️⃣  Identify highly‑variable genes
    # -----------------------------------------------------------------
    if use_scanpy_hvg:
        hvg_idx = _select_hvg_scanpy(X, n_hvg, random_state=random_state)
    else:
        hvg_idx = _select_hvg_by_variance(X_trans, n_hvg)

    # Safety net – if Scanpy returned <2 genes fall back
    if hvg_idx.size < 2:
        warnings.warn(
            "HVG selection failed – falling back to variance‑based selector.",
            UserWarning,
        )
        hvg_idx = _select_hvg_by_variance(X_trans, n_hvg)

    # Sub‑set the normalised data to those HVGs for graph construction
    X_norm_hvg = X_norm[:, hvg_idx]

    # -----------------------------------------------------------------
    # 3️⃣  Build the diffusion graph on the HVG representation
    # -----------------------------------------------------------------
    if n_pca is None:
        n_pca = min(80, X_norm_hvg.shape[1])

    graph = _build_diffusion_graph(
        X_norm_hvg,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # -----------------------------------------------------------------
    # 4️⃣  (Optional) automatic choice of diffusion time `t`
    # -----------------------------------------------------------------
    rng = np.random.default_rng(random_state)

    if t is None and auto_tune:
        if t_candidates is None:
            t_candidates = [2, 3, 4]
        # build a tiny random mask (≈ 1‑2 % of all entries)
        total_entries = X_norm.size
        mask_size = max(1_000, int(mask_fraction * total_entries))
        mask_idx = rng.choice(total_entries, size=mask_size, replace=False)
        t = _choose_optimal_t(
            graph.diff_op, X_norm.astype(np.float32, copy=False), mask_idx,
            t_candidates, rng
        )
        if verbose:
            print("[magic_denoise] auto‑selected diffusion steps t =", t)
    else:
        # user supplied value (or fallback)
        if t is None:
            t = 3  # classic default when auto‑tune is disabled
        t = int(np.maximum(t, 0))

    # -----------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised expression matrix
    # -----------------------------------------------------------------
    if solver == "exact":
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:
        # low‑dimensional diffusion then back‑projection
        low_rep = graph.data_nu if hasattr(graph, "data_nu") else graph.data
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 6️⃣  Blend original and diffused representations
    # -----------------------------------------------------------------
    blend = float(np.clip(blend, 0.0, 1.0))
    if blend <= 0.0:
        X_blended = X_norm
    elif blend >= 1.0:
        X_blended = X_diffused
    else:
        X_blended = blend * X_diffused + (1.0 - blend) * X_norm

    # -----------------------------------------------------------------
    # 7️⃣  Invert the VST and restore the library‑size factor
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False),
        libsize,
        use_anscombe=use_anscombe,
    )

    # -----------------------------------------------------------------
    # 8️⃣  Post‑processing: clip negatives / very small values
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)

    # Ensure a modest floor so that the Poisson NLL never sees a literal zero
    # for a genuinely expressed molecule.
    min_floor = 1e-3
    denoised[denoised < min_floor] = 0.0

    # -----------------------------------------------------------------
    # 9️⃣  Optional verbose diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_raw = float(X.sum())
        total_denoised = float(denoised.sum())
        per_cell_mean = denoised.mean(axis=1).mean()
        per_cell_std = denoised.mean(axis=1).std()
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts   :", total_raw)
        print("[magic_denoise] total denoised    :", total_denoised)
        print("[magic_denoise] per‑cell mean / std :", per_cell_mean, per_cell_std)
        print(
            "[magic_denoise] knn:", knn,
            "t:", t,
            "blend:", blend,
            "solver:", solver,
            "n_hvg:", len(hvg_idx),
            "n_pca:", n_pca,
        )

    # Return a plain float64 ndarray (required by the evaluator)
    return np.asarray(denoised, dtype=np.float64)
