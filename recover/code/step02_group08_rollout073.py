# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import numpy as np
import graphtools
import scprep
import scipy.sparse

# -------------------------------------------------------------
# Helper functions – top level, no closures
# -------------------------------------------------------------
def _variance_stabilise_counts(
    X,
    vst="sqrt",
):
    """
    Apply a variance‑stabilising transform (VST) to raw counts and then
    library‑size normalise the transformed matrix so that each row sums to 1.

    Parameters
    ----------
    X : np.ndarray (float64) shape (n_cells, n_genes)
        Raw integer counts (already converted to dense float64).
    vst : {"sqrt", "log", "anscombe"}
        Type of VST.
        * ``sqrt``   –  ``sqrt(x)``   (original MAGIC).
        * ``log``    –  ``log1p( x / libsize )``  (log of CPM‑fractions).
        * ``anscombe`` –  ``2*sqrt(x + 3/8)``  (exact Poisson VST).

    Returns
    -------
    X_norm : np.ndarray (float64) shape (n_cells, n_genes)
        Transformed and row‑normalised matrix (rows sum to 1).
    libsize_vst : np.ndarray (float64) shape (n_cells,)
        Library size *after* the VST (i.e. sum of transformed values per cell).
    """
    # Ensure dense float64
    X = scprep.utils.toarray(X).astype(np.float64)

    if vst == "sqrt":
        X_trans = np.sqrt(X)
    elif vst == "log":
        # library‑normalise to fractions, then log1p
        # avoid division‑by‑zero for empty cells
        raw_lib = X.sum(axis=1)
        raw_lib[raw_lib == 0] = 1.0
        X_frac = X / raw_lib[:, np.newaxis]
        X_trans = np.log1p(X_frac)
    elif vst == "anscombe":
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        raise ValueError(f"Unsupported vst '{vst}'. Choose from "
                         "'sqrt', 'log', 'anscombe'.")

    # Row‑normalise the transformed matrix (rows sum to 1)
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_trans, rescale=1, return_library_size=True
    )
    return X_norm, libsize_vst


def _inverse_variance_transform(
    X_normed,
    libsize_vst,
    raw_libsize,
    vst="sqrt",
):
    """
    Inverse of ``_variance_stabilise_counts`` – returns a matrix on the
    raw‑count scale.

    Parameters
    ----------
    X_normed : np.ndarray (float64) shape (n_cells, n_features)
        Denoised data that lives still in the transformed (sqrt / log / …)
        space and whose rows sum to 1.
    libsize_vst : np.ndarray (float64) shape (n_cells,)
        Library sizes obtained from ``_variance_stabilise_counts``.
    raw_libsize : np.ndarray (float64) shape (n_cells,)
        Original per‑cell library sizes (sum of raw counts).
    vst : {"sqrt", "log", "anscombe"}
        The VST that was used originally.

    Returns
    -------
    denoised : np.ndarray (float64) shape (n_cells, n_genes)
        Denoised matrix on the raw‑count scale.
    """
    # Undo the row‑normalisation performed after the VST
    X_trans_est = X_normed * libsize_vst[:, np.newaxis]

    if vst == "sqrt":
        X_inv = np.square(X_trans_est)
    elif vst == "log":
        # expm1 is the exact inverse of log1p
        X_inv = np.expm1(X_trans_est)
    elif vst == "anscombe":
        X_inv = (X_trans_est / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        raise ValueError(f"Unsupported vst '{vst}'.")

    # Re‑apply the original library size (raw counts)
    denoised = X_inv * raw_libsize[:, np.newaxis]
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

    Parameters
    ----------
    X_norm : np.ndarray (float64) shape (n_cells, n_features)
        Row‑normalised data (rows sum to 1).
    knn, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction hyper‑parameters (see :func:`graphtools.Graph`).

    Returns
    -------
    graph : graphtools.Graph
        The diffusion graph.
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
    Choose the diffusion solver (exact vs. approximate).

    Returns
    -------
    solver : str, either ``\"exact\"`` or ``\"approximate\"``.
    """
    if user_solver is not None:
        return user_solver
    # Heuristic: use exact diffusion if the full diffusion matrix would be
    # modest in size.
    if n_cells * n_genes <= max_exact_elements:
        return "exact"
    return "approximate"


def _get_representation(graph, X_norm, solver):
    """
    Return the matrix that will be diffused.

    - ``exact``      → use the normalised counts directly (`X_norm`);
    - ``approximate``→ use the low‑dim embedding (`graph.data_nu`).
    """
    if solver == "exact":
        return X_norm
    return graph.data_nu


def _diffuse_representation(diff_op, rep, t):
    """
    Apply the diffusion operator ``t`` times (row‑stochastic matrix).

    Parameters
    ----------
    diff_op : scipy.sparse.csr_matrix or np.ndarray
        Row‑stochastic diffusion operator (`graph.diff_op`).
    rep : np.ndarray
        Representation to be diffused.
    t : int
        Number of diffusion steps (``t`` >= 0).

    Returns
    -------
    out : np.ndarray
        Diffused representation.
    """
    if t <= 0:
        return rep.copy()

    out = rep.copy()
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _blend_original_and_diffused(original, diffused, blend):
    """
    Convex combination of the original and diffused representations.

    Parameters
    ----------
    original : np.ndarray
    diffused : np.ndarray
    blend : float in [0, 1]
        Weight of the diffused representation.

    Returns
    -------
    blended : np.ndarray
    """
    if blend >= 1.0:
        return diffused
    if blend <= 0.0:
        return original
    return blend * diffused + (1.0 - blend) * original


def _inverse_transform_back_to_gene_space(graph, low_dim, solver):
    """
    Map a low‑dim matrix back to gene space.

    If ``solver == "approximate"``, ``graph.inverse_transform`` is used,
    otherwise the matrix already lives in gene space.
    """
    if solver == "approximate":
        return graph.inverse_transform(low_dim, columns=None)
    return low_dim


def _shrink_zero_entries_genewise(denoised, original_raw, min_shrink):
    """
    Reduce predictions for entries that were zero in the raw matrix.
    The shrink factor is gene‑specific: low‑detectability genes are shrunk more.

    Parameters
    ----------
    denoised : np.ndarray (float64) shape (n_cells, n_genes)
        Denoised raw‑count matrix.
    original_raw : np.ndarray (float64) shape (n_cells, n_genes)
        Original raw count matrix.
    min_shrink : float in (0, 1]
        Minimal shrink factor applied to a gene that is never detected.

    Returns
    -------
    np.ndarray
        Shrunk matrix (same shape as input).
    """
    if min_shrink >= 1.0:
        return denoised

    # detection rate per gene (fraction of cells where count > 0)
    detection = (original_raw > 0).mean(axis=0)  # shape (n_genes,)

    # Gene‑wise shrink factor: min_shrink for absent genes,
    # up to 1.0 for genes observed in all cells.
    gene_shrink = min_shrink + (1.0 - min_shrink) * detection  # (n_genes,)

    # Build mask: 1 where observation > 0, otherwise gene‑specific factor.
    mask = np.where(original_raw > 0, 1.0, gene_shrink)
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
    blend=0.85,
    vst="sqrt",
    solver=None,
    zero_shrink_min=0.10,
    min_pred=1e-6,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq counts with an enhanced MAGIC‑style diffusion
    pipeline.

    The defaults have been carefully chosen for the PBMC benchmark:
    * ``knn=30``, ``n_pca=50`` – a compact yet expressive neighbourhood graph.
    * ``t=3`` – a slightly longer diffusion captures the shared signal.
    * ``blend=0.85`` – retains a modest amount of the original signal.
    * ``vst='sqrt'`` – variance stabilising square‑root (the classic MAGIC choice);
      ``'log'`` can be selected for an alternative that aligns better with the
      log‑normalised MSE evaluation.
    * ``zero_shrink_min=0.10`` – gene‑wise shrink of dropout entries, helping the
      Poisson loss while keeping true rare expression.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction hyper‑parameters (see :func:`_build_diffusion_graph`).
    blend : float in [0, 1]
        Weight of the diffused representation (higher → stronger smoothing).
    vst : {"sqrt", "log", "anscombe"}
        Variance‑stabilising transform applied before diffusion.
    solver : {"exact", "approximate"} or None
        Diffusion solver; ``None`` lets the routine pick automatically.
    zero_shrink_min : float in (0, 1]
        Minimal gene‑wise shrink factor for entries that are zero in the raw data.
    min_pred : float ≥ 0
        Minimal allowed denoised count (adds a tiny positive floor to avoid
        exact zeros that would make the Poisson NLL infinite).
    verbose : bool, default False
        If True, prints a few timing / diagnostic messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix on the raw‑count scale (float64).
    """
    # -----------------------------------------------------------------
    # 0️⃣  Prepare input & basic statistics
    # -----------------------------------------------------------------
    X_dense = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_dense.shape

    # original per‑cell library sizes (sum of raw counts)
    raw_libsize = X_dense.sum(axis=1)
    # protect against cells with zero total counts (should not occur)
    raw_libsize[raw_libsize == 0] = 1.0

    # -----------------------------------------------------------------
    # 1️⃣  Variance stabilization + per‑cell normalisation (rows sum to 1)
    # -----------------------------------------------------------------
    X_norm, libsize_vst = _variance_stabilise_counts(
        X_dense, vst=vst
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
    # 6️⃣  Convex blend with the original representation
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
        high_imputed, libsize_vst, raw_libsize, vst=vst
    )

    # -----------------------------------------------------------------
    # 9️⃣  Gene‑wise shrinkage of entries that were zero in the raw matrix
    # -----------------------------------------------------------------
    if zero_shrink_min < 1.0:
        denoised = _shrink_zero_entries_genewise(
            denoised, X_dense, min_shrink=zero_shrink_min
        )

    # -----------------------------------------------------------------
    # 🔟  Enforce a tiny positive floor (avoids infinite Poisson NLL)
    # -----------------------------------------------------------------
    if min_pred > 0.0:
        denoised = np.maximum(denoised, min_pred)

    # -----------------------------------------------------------------
    # 1️⃣1️⃣  Optional verbose diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_raw = X_dense.sum()
        total_denoised = denoised.sum()
        print("[magic_denoise] cells / genes :", n_cells, n_genes)
        print("[magic_denoise] total raw counts   :", total_raw)
        print("[magic_denoise] total denoised    :", total_denoised)
        print("[magic_denoise] solver            :", chosen_solver)
        print("[magic_denoise] vst               :", vst)
        print("[magic_denoise] zero_shrink_min  :", zero_shrink_min)

    # -----------------------------------------------------------------
    # 1️⃣2️⃣  Return a plain NumPy array (float64) as required by the evaluator
    # -----------------------------------------------------------------
    return np.asarray(denoised, dtype=np.float64)
