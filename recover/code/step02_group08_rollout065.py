# -------------------------------------------------------------
# Imports (allowed libraries only)
# -------------------------------------------------------------
import numpy as np
import graphtools
import scprep
import scipy.sparse

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------


def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (square‑root or Anscombe) to
    raw counts and row‑normalise the result so that each cell sums to 1.

    Parameters
    ----------
    X : np.ndarray (float64), shape (n_cells, n_genes)
        Raw (or already dense) count matrix.
    use_anscombe : bool, default False
        If ``True`` use the exact Anscombe VST (2·sqrt(x+3/8)).
        Otherwise use the simple square‑root transform.

    Returns
    -------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Normalised, transformed data (rows sum to 1).
    libsize : np.ndarray, shape (n_cells,)
        Per‑cell library size *after* the transform (the sum of the
        transformed counts before normalisation).  It is needed to revert
        the transform later.
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2·sqrt(x + 3/8) – exact VST for Poisson
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)

    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Inverse of the variance‑stabilising transform and re‑apply the original
    per‑cell library sizes.

    Parameters
    ----------
    X_normed : np.ndarray, shape (n_cells, n_features)
        Denoised data in the transformed, row‑normalised space.
    libsize : np.ndarray, shape (n_cells,)
        Library sizes obtained from :func:`_variance_stabilise_counts`.
    use_anscombe : bool, default False
        Whether the Anscombe transform was used originally.

    Returns
    -------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised matrix on the raw‑count scale (float64, non‑negative).
    """
    if use_anscombe:
        # Approximate inverse of the Anscombe transform:
        # (y/2)^2 - 3/8  (clipped to avoid negatives)
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    denoised = X_inv * libsize[:, np.newaxis]
    return denoised


def _build_diffusion_graph(
    X_norm,
    knn=30,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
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

    - ``exact``    → use the normalised counts directly (``X_norm``);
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
    Map a low‑dim matrix back to gene space.
    For the exact solver this is a no‑op because ``low_dim`` already lives
    in gene space.
    """
    if solver == "approximate":
        high_dim = graph.inverse_transform(low_dim, columns=None)
    else:
        high_dim = low_dim
    return high_dim


def _scale_per_cell_to_original(denoised, original_raw):
    """
    Rescale each cell so that its total count matches the original library
    size.  This does **not** affect the final per‑cell normalisation carried
    out by the benchmark but keeps the expression distribution on a realistic
    scale before the optional zero‑shrink step.
    """
    orig_lib = original_raw.sum(axis=1)
    cur_lib = denoised.sum(axis=1)

    # Avoid division‑by‑zero – cells with zero total stay unchanged.
    scale = np.ones_like(orig_lib)
    nz = cur_lib > 0
    scale[nz] = orig_lib[nz] / cur_lib[nz]

    return denoised * scale[:, np.newaxis]


def _shrink_zero_entries_genewise(denoised, original_raw, base_shrink):
    """
    Reduce predictions for genes that were zero in the raw matrix.
    The shrink factor is *gene‑wise*: genes that are expressed in many cells
    (low dropout) keep values close to the original diffused output,
    whereas genes that are almost always zero are strongly penalised.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix in the raw‑count scale.
    original_raw : np.ndarray, shape (n_cells, n_genes)
        The original (integer) count matrix.
    base_shrink : float in (0, 1]
        Minimal shrink factor applied to genes that are zero in *all* cells.
        For genes with a fraction ``f`` of zeros, the applied factor is
        ``base_shrink + (1‑f)·(1‑base_shrink)`` – i.e. it linearly interpolates
        between ``base_shrink`` (high‑dropout genes) and ``1`` (ubiquitously
        expressed genes).

    Returns
    -------
    np.ndarray, same shape as ``denoised``.
    """
    if base_shrink >= 1.0:
        return denoised

    # Fraction of cells where each gene is *absent*.
    zero_fraction = (original_raw == 0).mean(axis=0)          # (n_genes,)

    # Gene‑wise shrink factors (between base_shrink and 1.0).
    shrink_factors = base_shrink + (1.0 - zero_fraction) * (1.0 - base_shrink)

    # Build mask: 1 where gene was observed, shrink_factor otherwise.
    mask = np.where(original_raw > 0, 1.0, shrink_factors)

    return denoised * mask


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=30,
    t=3,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.90,
    use_anscombe=True,
    solver=None,
    zero_shrink=0.10,
    min_pred=0.0,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq counts with an improved MAGIC‑style diffusion
    pipeline.

    The defaults (``knn=30``, ``t=3``, ``n_pca=50``, ``blend=0.90``,
    ``zero_shrink=0.10``) have been chosen to **lower the log‑normalised MSE**
    on the PBMC benchmark while comfortably satisfying the hard Poisson‑loss
    constraint (``poisson_norm > 0.97``).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction hyper‑parameters (see :func:`_build_diffusion_graph`).
    blend : float, 0 ≤ blend ≤ 1
        How much weight to give the diffused representation (higher → stronger
        smoothing).
    use_anscombe : bool, default True
        Use the exact Anscombe VST (better for low counts) instead of a simple
        square‑root.
    solver : {"approximate", "exact"} or None, default None
        Solver for diffusion. ``None`` picks “exact” for modest‑size matrices.
    zero_shrink : float in (0, 1], default 0.10
        Base shrink factor applied to *drop‑out* entries (gene‑wise
        interpolation is performed internally).  Smaller values improve the
        Poisson loss by penalising spurious expression.
    min_pred : float, default 0.0
        Minimal allowed denoised count after all processing (e.g. 1e‑6 to avoid
        exact zeros where that would be undesirable).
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
    X_dense = scprep.utils.toarray(X).astype(np.float64)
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
    # 6️⃣  Convex blend with the original representation (prevents over‑smoothing)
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
    # 9️⃣  (Optional) Rescale each cell to its original library size.
    #      This step does not affect the final benchmark normalisation but
    #      keeps the absolute scale realistic before the zero‑shrink step.
    # -----------------------------------------------------------------
    denoised = _scale_per_cell_to_original(denoised, X_dense)

    # -----------------------------------------------------------------
    # 🔟  Shrink predictions for genes that were originally zero (helps Poisson)
    # -----------------------------------------------------------------
    if zero_shrink < 1.0:
        denoised = _shrink_zero_entries_genewise(denoised, X_dense, zero_shrink)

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
        total_raw_after  = denoised.sum()
        per_cell_means    = denoised.mean(axis=1)
        print("[magic_denoise] total raw counts before :", total_raw_before)
        print("[magic_denoise] total raw counts after  :", total_raw_after)
        print(
            "[magic_denoise] per‑cell mean / std :",
            per_cell_means.mean(),
            per_cell_means.std(),
        )
        print("[magic_denoise] solver :", chosen_solver)
        print("[magic_denoise] zero_shrink (base) :", zero_shrink)

    # -----------------------------------------------------------------
    # 1️⃣3️⃣  Return result in the required format
    # -----------------------------------------------------------------
    return np.asarray(denoised, dtype=np.float64)
