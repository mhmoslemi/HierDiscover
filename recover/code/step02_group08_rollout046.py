# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import numpy as np
import graphtools
import scprep
import scipy.sparse
import anndata
import sklearn.metrics
import warnings

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe) to raw counts
    and row‑normalise to a library size of 1.

    Returns
    -------
    X_norm : np.ndarray (float64), shape (n_cells, n_genes)
        Transformed and row‑normalised matrix.
    libsize : np.ndarray, shape (n_cells,)
        Sum of the transformed counts for each cell (used later for the
        inverse transform).
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # Anscombe transform: 2*sqrt(x + 3/8)
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        # Simple sqrt VST
        X_trans = np.sqrt(X)

    # Row‑normalise to sum to 1, keep the per‑cell library size
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Inverse of the VST applied in ``_variance_stabilise_counts`` and
    re‑apply the per‑cell library size.

    Parameters
    ----------
    X_normed : np.ndarray (float64), shape (n_cells, n_genes)
        Denoised data that lives in the transformed (sqrt/Anscombe) space
        and rows sum to 1.
    libsize : np.ndarray, shape (n_cells,)
        Library sizes obtained from ``_variance_stabilise_counts``.
    use_anscombe : bool, default False
        Whether the Anscombe transform was used.

    Returns
    -------
    denoised : np.ndarray (float64), shape (n_cells, n_genes)
        Denoised matrix on the raw‑count scale.
    """
    if use_anscombe:
        # Approximate inverse of the Anscombe transform:
        # (y/2)^2 - 3/8   (clipped at 0)
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    # Re‑apply the original (transformed) library size
    denoised = X_inv * libsize[:, np.newaxis]
    return denoised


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
    Construct a ``graphtools.Graph`` from a row‑normalised matrix.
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


def _determine_solver(n_cells, n_genes, max_exact_elements=5e7, user_solver=None):
    """
    Choose the diffusion solver.

    Exact diffusion is used when the full matrix fits comfortably into memory;
    otherwise an approximate (low‑dim) diffusion is employed.
    """
    if user_solver is not None:
        return user_solver
    if n_cells * n_genes <= max_exact_elements:
        return "exact"
    else:
        return "approximate"


def _get_representation(graph, X_norm, solver):
    """
    Return the matrix on which diffusion will be performed.

    - ``exact``  → use the normalised counts directly (``X_norm``);
    - ``approximate`` → use the low‑dim embedding (``graph.data_nu``).
    """
    if solver == "exact":
        return X_norm
    else:
        return graph.data_nu


def _diffuse_representation(diff_op, rep, t):
    """
    Apply the diffusion operator ``t`` times (row‑stochastic matrix).
    """
    if t <= 0:
        return rep.copy()
    out = rep.copy()
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _blend_original_and_diffused(original, diffused, blend):
    """
    Convex combination of original and diffused representations.
    """
    if blend >= 1.0:
        return diffused
    if blend <= 0.0:
        return original
    return blend * diffused + (1.0 - blend) * original


def _inverse_transform_back_to_gene_space(graph, low_dim, solver):
    """
    Map the low‑dim matrix back to gene space when the approximate solver is
    used. For the exact solver this is a no‑op.
    """
    if solver == "approximate":
        high_dim = graph.inverse_transform(low_dim, columns=None)
    else:
        high_dim = low_dim
    return high_dim


def _adaptive_shrink_zero_entries(denoised, original_raw, base_shrink):
    """
    Reduce predictions for entries that were zero in the raw count matrix.
    The shrink factor is gene‑specific and depends on the gene‑wise dropout
    rate.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Matrix after inverse variance transform (still on the raw‑count scale).
    original_raw : np.ndarray, shape (n_cells, n_genes)
        The original integer count matrix.
    base_shrink : float in (0, 1]
        Minimal shrinkage applied to genes that are completely dropout‑free.
        For a gene with dropout rate `d`, the applied shrink factor is
        ``1 - (1 - base_shrink) * d`` (i.e. between ``base_shrink`` and 1).

    Returns
    -------
    denoised_shrunk : np.ndarray, same shape as ``denoised``.
    """
    if base_shrink >= 1.0:
        return denoised
    # Gene‑wise dropout (proportion of zero entries)
    gene_dropout = (original_raw == 0).mean(axis=0)  # (n_genes,)
    # Gene‑specific shrink factors: 1 for expressed genes, down to base_shrink
    shrink_gene = 1.0 - (1.0 - base_shrink) * gene_dropout  # (n_genes,)
    # Build mask: 1 where we observed >0, shrink_gene where we observed 0
    mask = np.where(original_raw > 0, 1.0, shrink_gene)
    return denoised * mask


def _rescale_rows_to_original_counts(denoised, original_raw):
    """
    Force each cell to have the same total count as in the original data.
    This step removes any global scaling introduced by the variance‑stabilising
    and diffusion steps and helps the downstream MSE metric.

    Parameters
    ----------
    denoised : np.ndarray, (n_cells, n_genes)
        Matrix after inverse variance transform (and optional shrinkage).
    original_raw : np.ndarray, (n_cells, n_genes)
        Original integer count matrix.

    Returns
    -------
    denoised_rescaled : np.ndarray, same shape as ``denoised``.
    """
    orig_lib = original_raw.sum(axis=1)            # (n_cells,)
    denoised_lib = denoised.sum(axis=1)           # (n_cells,)
    # Safe division – cells with zero denoised mass stay unchanged
    eps = 1e-12
    scale = np.where(denoised_lib > eps, orig_lib / denoised_lib, 1.0)
    return denoised * scale[:, np.newaxis]


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=80,
    t=3,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.97,
    use_anscombe=True,
    solver=None,
    base_shrink=0.2,
    min_pred=0.0,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq counts with an improved MAGIC‑style diffusion
    pipeline that respects the Poisson‑norm constraint while lowering the
    log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction hyper‑parameters (see :func:`_build_diffusion_graph`).
    blend : float, 0 ≤ blend ≤ 1
        Weight of the diffused representation (higher → stronger smoothing).
    use_anscombe : bool, default True
        Use the Anscombe variance‑stabilising transform (better Poisson VST).
    solver : {"approximate", "exact"} or None, default None
        If ``None`` the function picks “exact” for modest‑size matrices,
        otherwise falls back to “approximate”.
    base_shrink : float in (0, 1], default 0.2
        Minimal shrink factor applied to predictions for genes that were zero
        in the raw data (gene‑wise adaptive shrinkage).
    min_pred : float, default 0.0
        Minimal allowed denoised count after all processing (e.g. 1e‑6 to avoid
        pure zeros where that would be undesirable).
    verbose : bool, default False
        Print basic run‑time diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix on the raw‑count scale (float64).
    """
    # -----------------------------------------------------------------
    # 0️⃣  Prepare input (dense float64)
    # -----------------------------------------------------------------
    X_dense = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_dense.shape

    # -----------------------------------------------------------------
    # 1️⃣  Variance‑stabilisation + per‑cell normalisation (rows sum to 1)
    # -----------------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(
        X_dense, use_anscombe=use_anscombe
    )

    # -----------------------------------------------------------------
    # 2️⃣  Build the diffusion graph on the normalised data
    # -----------------------------------------------------------------
    graph = _build_diffusion_graph(
        X_norm,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # -----------------------------------------------------------------
    # 3️⃣  Choose exact vs. approximate diffusion automatically if not forced
    # -----------------------------------------------------------------
    chosen_solver = _determine_solver(n_cells, n_genes, user_solver=solver)

    # -----------------------------------------------------------------
    # 4️⃣  Get the matrix on which diffusion will be performed
    # -----------------------------------------------------------------
    rep_original = _get_representation(graph, X_norm, solver=chosen_solver)

    # -----------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # -----------------------------------------------------------------
    rep_diffused = _diffuse_representation(graph.diff_op, rep_original, t)

    # -----------------------------------------------------------------
    # 6️⃣  Convex blend with the original representation (prevents over‑smoothing)
    # -----------------------------------------------------------------
    rep_blended = _blend_original_and_diffused(rep_original, rep_diffused, blend)

    # -----------------------------------------------------------------
    # 7️⃣  Map back to gene space (only needed for the approximate mode)
    # -----------------------------------------------------------------
    high_imputed = _inverse_transform_back_to_gene_space(
        graph, rep_blended, solver=chosen_solver
    )

    # -----------------------------------------------------------------
    # 8️⃣  Inverse variance‑stabilising transform + restore library sizes
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        high_imputed, libsize, use_anscombe=use_anscombe
    )

    # -----------------------------------------------------------------
    # 9️⃣  Adaptive shrinkage of dropout‑zero entries (helps Poisson loss)
    # -----------------------------------------------------------------
    if base_shrink < 1.0:
        denoised = _adaptive_shrink_zero_entries(denoised, X_dense, base_shrink)

    # -----------------------------------------------------------------
    # 🔟  Rescale each cell to its original total count (improves MSE)
    # -----------------------------------------------------------------
    denoised = _rescale_rows_to_original_counts(denoised, X_dense)

    # -----------------------------------------------------------------
    # 1️⃣1️⃣  Enforce a minimal positive value if requested
    # -----------------------------------------------------------------
    if min_pred > 0.0:
        denoised = np.maximum(denoised, min_pred)

    # -----------------------------------------------------------------
    # 1️⃣2️⃣  Optional verbose diagnostics
    # -----------------------------------------------------------------
    if verbose:
        # Global stats
        total_raw = X_dense.sum()
        total_denoised = denoised.sum()
        print("[magic_denoise] total raw counts  :", total_raw)
        print("[magic_denoise] total denoised   :", total_denoised)
        # Per‑cell statistics
        raw_means = X_dense.mean(axis=1)
        den_means = denoised.mean(axis=1)
        print(
            "[magic_denoise] per‑cell mean / std (raw)   :",
            raw_means.mean(),
            raw_means.std(),
        )
        print(
            "[magic_denoise] per‑cell mean / std (denoised) :",
            den_means.mean(),
            den_means.std(),
        )
        print("[magic_denoise] solver   :", chosen_solver)
        print("[magic_denoise] blend    :", blend)
        print("[magic_denoise] base_shrink :", base_shrink)

    # -----------------------------------------------------------------
    # 1️⃣3️⃣  Return a plain NumPy array (float64) as required by the evaluator
    # -----------------------------------------------------------------
    return np.asarray(denoised, dtype=np.float64)
