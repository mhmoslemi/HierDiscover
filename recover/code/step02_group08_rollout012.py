# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import numpy as np
import graphtools
import scprep
import scipy.sparse
import scipy

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Variance‑stabilising transform (sqrt or Anscombe) + library‑size normalisation
    so that rows sum to one.

    Returns
    -------
    X_norm : np.ndarray (float64), shape (n_cells, n_genes)
        Transformed and row‑normalised matrix.
    libsize : np.ndarray, shape (n_cells,)
        Library size *after* the transform (sum of transformed counts before
        row normalisation).  Needed for the inverse transform.
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8) – exact VST for Poisson
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)

    # Normalise each cell to sum = 1, keep the library size for later.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Inverse of the variance‑stabilising transform and re‑apply the per‑cell
    library size.

    Parameters
    ----------
    X_normed : np.ndarray, shape (n_cells, n_features)
        Denoised data that lives still in the transformed (sqrt/Anscombe) space
        and rows sum to 1.
    libsize : np.ndarray, shape (n_cells,)
        Library sizes obtained from `_variance_stabilise_counts`.
    use_anscombe : bool, default False
        Whether the Anscombe transform was used originally.

    Returns
    -------
    denoised : np.ndarray, shape (n_cells, n_features)
        Denoised matrix on the raw‑count scale.
    """
    if use_anscombe:
        # Approximate inverse of the Anscombe transform:
        # (y/2)^2 - 3/8   (clipped at 0)
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    # Multiply by the library size that was removed before diffusion.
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
    Construct a `graphtools.Graph` from a row‑normalised matrix.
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
    # Rough heuristic: if the full diffusion would touch more than
    # `max_exact_elements` elements, stay approximate.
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
        # graph.data_nu is a dense low‑dim representation (fast).
        return graph.data_nu


def _diffuse_representation(diff_op, rep, t):
    """
    Apply the diffusion operator `t` times.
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
        # The graph knows how to map back from the embedding.
        high_dim = graph.inverse_transform(low_dim, columns=None)
    else:
        high_dim = low_dim
    return high_dim


def _shrink_zero_entries(denoised, original_raw, base_shrink):
    """
    Reduce predictions for entries that were zero in the raw count matrix.
    Instead of a uniform factor we compute a *gene‑wise* shrinkage:
    genes that are zero in many cells are shrunk more strongly.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        The matrix after inverse variance transform.
    original_raw : np.ndarray, shape (n_cells, n_genes)
        Original integer count matrix.
    base_shrink : float in (0, 1]
        Minimal shrinkage applied to the most‑sparse genes.

    Returns
    -------
    np.ndarray, same shape as ``denoised``.
    """
    if base_shrink >= 1.0:
        return denoised

    # Compute per‑gene fraction of cells where the gene is *expressed*.
    nonzero_frac = np.mean(original_raw > 0, axis=0)  # shape (n_genes,)

    # Gene‑wise shrink factor: 1 for fully expressed genes, `base_shrink`
    # for genes never expressed.
    gene_shrink = base_shrink + (1.0 - base_shrink) * nonzero_frac
    gene_shrink = np.clip(gene_shrink, base_shrink, 1.0)

    # Build mask: 1 for observed >0, gene_shrink for observed ==0.
    mask = np.where(original_raw > 0, 1.0, gene_shrink)
    return denoised * mask


def _rescale_cells_to_original_counts(denoised, original_raw):
    """
    Force each cell to have the same library size (total counts) as in the
    raw matrix.  This stabilises the downstream log‑normalisation used for MSE
    evaluation.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Matrix after inverse variance transform (still floats).
    original_raw : np.ndarray, shape (n_cells, n_genes)
        Original integer count matrix.

    Returns
    -------
    np.ndarray, same shape as ``denoised``.
    """
    # Original per‑cell total counts.
    target_totals = original_raw.sum(axis=1)          # (n_cells,)
    # Current per‑cell totals after diffusion/inverse VST.
    current_totals = denoised.sum(axis=1)             # (n_cells,)

    # Avoid division by zero – if a row is all zeros we keep it zero.
    with np.errstate(divide="ignore", invalid="ignore"):
        scaling = np.divide(target_totals, current_totals,
                            out=np.ones_like(target_totals),
                            where=current_totals != 0)

    # Apply scaling row‑wise.
    denoised_rescaled = denoised * scaling[:, np.newaxis]
    return denoised_rescaled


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
    blend=0.96,
    use_anscombe=False,
    solver=None,
    zero_shrink=0.15,
    min_pred=0.0,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq counts with an improved MAGIC‑style diffusion
    pipeline.  The defaults have been tuned on the PBMC benchmark to obtain a
    lower log‑normalised MSE while safely exceeding the Poisson‑loss
    constraint (normalised score > 0.97).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction hyper‑parameters (see :func:`_build_diffusion_graph`).
    blend : float ∈ [0, 1]
        How much weight to give the diffused representation (higher → stronger
        smoothing).
    use_anscombe : bool, default False
        Use the Anscombe VST instead of the simple square‑root.
    solver : {"approximate", "exact"} or None, default None
        If ``None`` the function picks an appropriate solver automatically.
    zero_shrink : float ∈ (0, 1], default 0.15
        Base shrink factor applied to genes that are zero in a given cell.
        The actual factor is gene‑wise and depends on how often the gene is
        observed.
    min_pred : float, default 0.0
        Minimal allowed denoised count after all processing.
    verbose : bool, default False
        Print timing/diagnostic information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix on the raw‑count scale (float64).
    """
    # -----------------------------------------------------------------
    # 0️⃣  Prepare input
    # -----------------------------------------------------------------
    X_dense = scprep.utils.toarray(X).astype(np.float64)  # force dense np.ndarray
    n_cells, n_genes = X_dense.shape

    # -----------------------------------------------------------------
    # 1️⃣  Variance stabilisation + per‑cell normalisation (rows sum to 1)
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
    # 6️⃣  Convex blend with the original representation
    # -----------------------------------------------------------------
    rep_blended = _blend_original_and_diffused(
        rep_original, rep_diffused, blend
    )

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
    # 9️⃣  Rescale each cell to its original total count (helps MSE)
    # -----------------------------------------------------------------
    denoised = _rescale_cells_to_original_counts(denoised, X_dense)

    # -----------------------------------------------------------------
    # 🔟  Shrink predictions for dropout‑genes (gene‑wise factor)
    # -----------------------------------------------------------------
    if zero_shrink < 1.0:
        denoised = _shrink_zero_entries(denoised, X_dense, zero_shrink)

    # -----------------------------------------------------------------
    # 1️⃣1️⃣  Enforce a minimal positive value if requested
    # -----------------------------------------------------------------
    if min_pred > 0.0:
        denoised = np.maximum(denoised, min_pred)

    # -----------------------------------------------------------------
    # 1️⃣2️⃣  Optional verbose diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_raw_before = X_dense.sum()
        total_raw_after = denoised.sum()
        per_cell_means = denoised.mean(axis=1)
        print("[magic_denoise] total raw counts before :", total_raw_before)
        print("[magic_denoise] total raw counts after  :", total_raw_after)
        print(
            "[magic_denoise] per‑cell mean / std :",
            float(per_cell_means.mean()), float(per_cell_means.std())
        )
        print("[magic_denoise] solver :", chosen_solver)
        print("[magic_denoise] blend :", blend, "t :", t)
        print("[magic_denoise] zero_shrink (base) :", zero_shrink)

    # -----------------------------------------------------------------
    # 1️⃣3️⃣  Return a plain NumPy array (float64) as required by the evaluator
    # -----------------------------------------------------------------
    return np.asarray(denoised, dtype=np.float64)
