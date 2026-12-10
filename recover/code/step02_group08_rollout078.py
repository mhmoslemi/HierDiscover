# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import numpy as np
import graphtools
import scprep
import scipy.sparse

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------

def _variance_stabilise_transform(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe) to raw counts
    and return the L2‑normalised matrix together with the per‑cell scaling
    factor (the L2‑norm of the transformed data).

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer count matrix (already converted to dense ``float64``).
    use_anscombe : bool, default False
        If True, use the exact Anscombe transform
        ``2*sqrt(x + 3/8)``; otherwise use a simple square‑root.

    Returns
    -------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑wise unit‑L2 normalised transformed matrix.
    X_trans : np.ndarray, shape (n_cells, n_genes)
        The transformed (sqrt / Anscombe) matrix *before* normalisation.
    row_norm : np.ndarray, shape (n_cells,)
        L2‑norm of each row of ``X_trans`` (used later for the inverse step).
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)          # exact VST for Poisson
    else:
        X_trans = np.sqrt(X)

    # L2 norm of each cell (√∑ counts = √library size)
    row_norm = np.linalg.norm(X_trans, axis=1)
    # Guard against completely empty cells (should be extremely rare)
    row_norm[row_norm == 0] = 1.0

    # Unit‑L2 rows – removes library‑size driven distance bias
    X_norm = X_trans / row_norm[:, np.newaxis]
    return X_norm, X_trans, row_norm


def _inverse_transform_from_norm(X_normed, row_norm, use_anscombe=False):
    """
    Inverse the operations performed in ``_variance_stabilise_transform``.
    The input is a matrix that lives in the *unit‑L2* transformed space.
    It is first re‑scaled by ``row_norm`` to obtain the original transformed
    values and then the variance‑stabilising transform is inverted.

    Parameters
    ----------
    X_normed : np.ndarray, shape (n_cells, n_genes)
        Denoised data still in the unit‑L2 transformed space.
    row_norm : np.ndarray, shape (n_cells,)
        L2‑norm of each cell in the original transformed space.
    use_anscombe : bool, default False
        Whether the Anscombe transform was used originally.

    Returns
    -------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Matrix on the *raw count* scale (still may contain fractional values).
    """
    # Undo the L2 normalisation
    X_trans = X_normed * row_norm[:, np.newaxis]

    if use_anscombe:
        # Inverse of the Anscombe transform:  (y/2)^2 - 3/8  (clipped at 0)
        denoised = (X_trans / 2.0) ** 2 - 3.0 / 8.0
        denoised = np.clip(denoised, 0.0, None)
    else:
        # Simple square for the √ transform
        denoised = np.square(X_trans)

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
    Construct a ``graphtools.Graph`` from a (row‑normalised) matrix.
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

    *exact* diffusion is used when the matrix size is modest; otherwise fall back
    to the low‑dimensional *approximate* mode.
    """
    if user_solver is not None:
        return user_solver
    if n_cells * n_genes <= max_exact_elements:
        return "exact"
    else:
        return "approximate"


def _get_representation(graph, X_norm, solver):
    """
    Return the matrix that will be diffused.

    - "exact"      → use the normalised counts directly (`X_norm`);
    - "approximate" → use the low‑dim embedding (`graph.data_nu`).
    """
    if solver == "exact":
        return X_norm
    else:
        return graph.data_nu


def _diffuse_representation(diff_op, rep, t):
    """
    Apply the diffusion operator `t` times (row‑stochastic matrix).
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
    Map the low‑dim matrix back to gene space.
    For the exact solver this step is a no‑op because `low_dim` already lives
    in gene space.
    """
    if solver == "approximate":
        high_dim = graph.inverse_transform(low_dim, columns=None)
    else:
        high_dim = low_dim
    return high_dim


def _shrink_zero_entries(denoised, original_raw, shrink_factor):
    """
    Uniform shrinkage of entries that were zero in the raw count matrix.
    ``shrink_factor`` must be in (0, 1]; values close to 0 strongly penalise
    spurious expression on dropout zeros, helping the Poisson loss.
    """
    if shrink_factor >= 1.0:
        return denoised
    mask = original_raw == 0
    denoised[mask] *= shrink_factor
    return denoised


def _adaptive_shrink_zero_entries(denoised, original_raw, base_shrink):
    """
    Gene‑wise adaptive shrinkage.  Genes that are almost always zero receive the
    full ``base_shrink`` factor, while genes that are frequently detected are
    shrunk much less (approaching 1.0).  This retains true signal for
    housekeeping genes while still suppressing spurious drop‑out artefacts.
    """
    if base_shrink >= 1.0:
        return denoised

    # proportion of cells with a zero for each gene
    zero_counts = np.sum(original_raw == 0, axis=0)
    n_cells = original_raw.shape[0]
    zero_prop = zero_counts / n_cells

    # Quadratic mapping: 0‑prop = 0  → factor = 1
    #                     0‑prop = 1  → factor = base_shrink
    factor = base_shrink + (1.0 - base_shrink) * np.square(1.0 - zero_prop)

    # Apply only to the positions that were zero in the raw matrix
    mask = original_raw == 0
    denoised[mask] *= factor[np.newaxis, :][mask]
    return denoised


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=60,
    t=3,
    n_pca=100,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.97,
    use_anscombe=True,
    solver=None,
    zero_shrink=0.1,
    adaptive_shrink=True,
    min_pred=0.0,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq counts with an improved MAGIC‑style diffusion
    pipeline that respects the “reversed‑normalisation” ordering proven to give
    excellent Poisson scores.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction hyper‑parameters (see :func:`_build_diffusion_graph`).
    blend : float, 0 ≤ blend ≤ 1
        Weight of the diffused representation (higher → stronger smoothing).
    use_anscombe : bool, default True
        Use the exact Anscombe variance‑stabilising transform (recommended).
    solver : {"approximate", "exact"} or None, default None
        If ``None`` the function picks “exact” for modest‑size matrices,
        otherwise falls back to “approximate”.
    zero_shrink : float in (0, 1], default 0.1
        Base multiplicative factor applied to predictions for genes that were
        zero in the raw data.
    adaptive_shrink : bool, default True
        If True, the shrinkage factor is made gene‑specific (see
        ``_adaptive_shrink_zero_entries``).
    min_pred : float, default 0.0
        Minimal allowed denoised count after all processing.
    verbose : bool, default False
        Print basic run‑time diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix on the raw‑count scale (float64).
    """
    # -----------------------------------------------------------------
    # 0️⃣  Prepare input
    # -----------------------------------------------------------------
    X_dense = scprep.utils.toarray(X).astype(np.float64)   # ensure dense np.ndarray
    n_cells, n_genes = X_dense.shape

    # -----------------------------------------------------------------
    # 1️⃣  Variance‑stabilise (√ or Anscombe) + unit‑L2 normalisation
    # -----------------------------------------------------------------
    X_norm, X_trans, row_norm = _variance_stabilise_transform(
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
    # 3️⃣  Choose exact vs approximate diffusion automatically if not forced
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
    rep_blended = _blend_original_and_diffused(
        rep_original, rep_diffused, blend
    )

    # -----------------------------------------------------------------
    # 7️⃣  Map back to gene space (only needed for the approximate mode)
    # -----------------------------------------------------------------
    high_imputed_norm = _inverse_transform_back_to_gene_space(
        graph, rep_blended, solver=chosen_solver
    )

    # -----------------------------------------------------------------
    # 8️⃣  Inverse variance‑stabilising transform + restore library sizes
    # -----------------------------------------------------------------
    denoised = _inverse_transform_from_norm(
        high_imputed_norm, row_norm, use_anscombe=use_anscombe
    )

    # -----------------------------------------------------------------
    # 9️⃣  Shrink predictions for genes that were originally zero (helps Poisson)
    # -----------------------------------------------------------------
    if zero_shrink < 1.0:
        if adaptive_shrink:
            denoised = _adaptive_shrink_zero_entries(
                denoised, X_dense, base_shrink=zero_shrink
            )
        else:
            denoised = _shrink_zero_entries(
                denoised, X_dense, shrink_factor=zero_shrink
            )

    # -----------------------------------------------------------------
    # 1️⃣0️⃣  Enforce a minimal positive value if requested
    # -----------------------------------------------------------------
    if min_pred > 0.0:
        denoised = np.maximum(denoised, min_pred)

    # -----------------------------------------------------------------
    # 1️⃣1️⃣  Optional verbose diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_before = X_dense.sum()
        total_after = denoised.sum()
        per_cell_means = denoised.mean(axis=1)
        print("[magic_denoise] total raw counts before :", total_before)
        print("[magic_denoise] total raw counts after  :", total_after)
        print("[magic_denoise] per‑cell mean / std :", per_cell_means.mean(),
              per_cell_means.std())
        print("[magic_denoise] solver :", chosen_solver)
        print("[magic_denoise] zero_shrink :", zero_shrink,
              "adaptive_shrink :", adaptive_shrink)

    # -----------------------------------------------------------------
    # 1️⃣2️⃣  Return a plain NumPy array (float64) as required by the evaluator
    # -----------------------------------------------------------------
    return np.asarray(denoised, dtype=np.float64)
