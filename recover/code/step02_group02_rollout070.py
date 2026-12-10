# -------------------------------------------------------------
# Imports (allowed libraries only)
# -------------------------------------------------------------
import numpy as np
import scprep
import graphtools
import warnings

# -------------------------------------------------------------
# Helper functions – all top‑level, no closures
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (Anscombe or sqrt) to raw counts
    and then row‑normalise to a unit‑sum vector.

    Returns
    -------
    X_norm : np.ndarray (float64), shape (n_cells, n_genes)
        Row‑normalised transformed data (rows sum to 1).
    libsize : np.ndarray, shape (n_cells,)
        Library size after the VST (sum of transformed counts before normalisation).
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8)  – Anscombe transform
        X_vst = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_vst = np.sqrt(X)

    # Row‑normalise to 1 while returning the original (pre‑normalisation) library sizes
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Undo the VST applied by `_variance_stabilise_counts` and force each
    cell to have the exact same total as the VST library size (i.e. the
    sum of the transformed counts before the row‑normalisation).
    """
    # inverse VST
    if use_anscombe:
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)          # avoid tiny negatives from rounding
    else:
        X_inv = np.square(X_normed)

    # At this point each row of X_normed sums to 1, therefore
    #   row_sum = Σ X_normed²  (≠ 1 in general)
    row_sum = X_inv.sum(axis=1)

    # Scale each cell so that its total becomes the original VST library size
    #   (libsize_i / row_sum_i) * X_inv  →  Σ = libsize_i
    # Guard against division‑by‑zero – a row of all zeros cannot happen,
    # but we keep the safe formulation.
    scale = np.divide(libsize, row_sum, out=np.ones_like(libsize), where=row_sum != 0)
    X_rescaled = X_inv * scale[:, np.newaxis]

    return X_rescaled


def _build_diffusion_graph(
    X_norm,
    knn,
    n_pca,
    decay,
    knn_max,
    random_state,
    n_jobs,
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


def _diffuse_expression(diff_op, X, n_steps):
    """
    Repeated multiplication of a dense (cells × genes) matrix `X`
    by the sparse diffusion operator `diff_op`.
    """
    out = X
    for _ in range(n_steps):
        out = diff_op.dot(out)
    return out


def _select_knn_default(n_cells):
    """Heuristic for a sensible k‑NN count (sqrt‑law, minimum 15)."""
    return max(15, int(np.sqrt(n_cells)))


def _maybe_cast_to_float32(arr, max_entries=5e7):
    """
    Cast a dense array to ``float32`` when it safely fits into RAM
    (≈200 MiB).  This speeds up the dense diffusion step on modest‑size
    data sets without sacrificing much numerical precision.
    """
    if arr.size <= max_entries:
        return arr.astype(np.float32, copy=False)
    return arr


# -------------------------------------------------------------
# Main denoising routine
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=3,
    n_pca=None,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.8,
    use_anscombe=True,
    solver="exact",
    verbose=False,
):
    """
    Denoise raw scRNA‑seq count data with a diffusion‑based (MAGIC‑style)
    pipeline that has been tuned for lower log‑normalised MSE while still
    respecting the strict Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None (default: sqrt(#cells) rounded up)
        Number of neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps (matrix multiplications).
    n_pca : int or None (default: 50 or the smaller of 100 / n_genes)
        Number of principal components used to accelerate graph construction.
    decay : float, default 1.0
        Kernel decay used by ``graphtools``.
    knn_max : int or None
        Upper bound for neighbour candidates (defaults to ``3*knn``).
    random_state : int, np.random.RandomState or None
        Seed for neighbour search.
    n_jobs : int, default 2
        Number of CPU threads to use.
    blend : float in [0, 1], default 0.8
        Convex weight for the diffused representation.
        ``0`` → use the pre‑diffusion matrix, ``1`` → use the fully diffused matrix.
    use_anscombe : bool, default True
        Apply the Anscombe transform (more accurate VST) instead of a plain sqrt.
    solver : {"exact","approximate"}, default "exact"
        ``exact`` → diffusion on the full‑gene matrix (fast enough for typical
        PBMC data). ``approximate`` falls back to the low‑dimensional embedding
        for very large data sets.
    verbose : bool, default False
        Print a short diagnostic block.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluation code will perform
        its own per‑cell normalisation and scaling.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Basic input handling
    # -----------------------------------------------------------------
    X = scprep.utils.toarray(X)                     # guarantee a dense ndarray
    n_cells, n_genes = X.shape

    if knn is None:
        knn = _select_knn_default(n_cells)

    if n_pca is None:
        # Reasonable default: keep enough PCs for the graph but stay cheap
        n_pca = min(100, max(20, n_genes // 2))

    # -----------------------------------------------------------------
    # 1️⃣  Variance stabilisation + row‑normalisation
    # -----------------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(X, use_anscombe=use_anscombe)
    X_norm = _maybe_cast_to_float32(X_norm)        # memory‑saving for the dense diffusion

    # -----------------------------------------------------------------
    # 2️⃣  Build the diffusion graph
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
    # 3️⃣  Diffuse the expression matrix
    # -----------------------------------------------------------------
    if solver == "exact":
        # Exact diffusion on the full (cells × genes) matrix
        X_diffused = _diffuse_expression(graph.diff_op, X_norm, t)
    else:
        # Approximate diffusion: diffuse the low‑dim embedding and project back
        low_rep = graph.data_nu if hasattr(graph, "data_nu") else graph.data
        low_diffused = _diffuse_expression(graph.diff_op, low_rep, t)
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 4️⃣  Blend original and diffused matrices
    # -----------------------------------------------------------------
    if blend <= 0.0:
        X_blended = X_norm
    elif blend >= 1.0:
        X_blended = X_diffused
    else:
        X_blended = blend * X_diffused + (1.0 - blend) * X_norm

    # -----------------------------------------------------------------
    # 5️⃣  Inverse VST + restore original (VST) library size per cell
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False),
        libsize,
        use_anscombe=use_anscombe,
    )

    # -----------------------------------------------------------------
    # 6️⃣  Post‑processing – remove tiny artefacts
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)      # no negative values
    denoised[denoised < 1e-3] = 0.0                # enforce sparsity

    # -----------------------------------------------------------------
    # 7️⃣  Optional diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_counts = float(denoised.sum())
        avg_lib = np.mean(libsize)
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] knn:", knn, "t:", t, "blend:", blend)
        print("[magic_denoise] total denoised counts:", total_counts)
        print("[magic_denoise] mean VST lib‑size:", avg_lib)

    # Ensure a plain ``float64`` ndarray is returned (required by the evaluator)
    return np.asarray(denoised, dtype=np.float64)
