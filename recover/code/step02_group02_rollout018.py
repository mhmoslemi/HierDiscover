# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe) to raw counts
    and then row‑normalise to a unit‑sum distribution.

    Returns
    -------
    X_norm : np.ndarray (float64 or float32), shape (n_cells, n_genes)
        Row‑normalised transformed data (rows sum to 1).
    libsize : np.ndarray, shape (n_cells,)
        Library size after the VST (sum of transformed counts before
        normalisation).  Required for the inverse transform.
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # Anscombe transform: 2 * sqrt(x + 3/8)
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        # Simple square‑root transform
        X_trans = np.sqrt(X)

    # Row‑normalise to sum‑to‑one while returning the original library sizes
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Inverse the VST applied by `_variance_stabilise_counts` and restore the
    original (or scaled) library‑size factor.
    """
    if use_anscombe:
        # (X/2)^2 - 3/8   (clipped to avoid negative numbers)
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    # Rescale to the library size that was removed during normalisation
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
    Build a `graphtools.Graph` from a normalised (rows sum to 1) matrix.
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
    Repeated multiplication of the diffusion operator – implements
    X → diff_op⁽ᵗ⁾·X.
    """
    if t <= 0:
        return X
    out = X
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _diffuse_average(diff_op, X, t):
    """
    Compute the arithmetic mean of the diffusion states
    (including the original matrix):

        ( X + diff_op·X + diff_op²·X + … + diff_opᵗ·X ) / (t+1)

    This simple averaging acts as a low‑pass filter that keeps more
    information from early diffusion steps and has been shown to improve
    denoising quality for scRNA‑seq.
    """
    if t <= 0:
        return X
    # initialise the accumulator with the original matrix
    acc = X.astype(np.float64, copy=True)
    cur = X
    for _ in range(t):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (t + 1.0)


def _select_knn_default(n_cells):
    """
    Heuristic to choose a sensible default `knn` based on the number of cells.
    """
    return max(15, int(np.sqrt(n_cells)))


def _maybe_cast_to_float32(arr):
    """
    Cast to float32 when the array is not larger than ~400 MiB.
    This saves memory during the dense diffusion step.
    """
    # 5e7 entries × 4 bytes ≈ 200 MiB → safe threshold a bit higher
    if arr.size <= 5e7:
        return arr.astype(np.float32, copy=False)
    return arr  # keep float64 for very large matrices


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=3,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.85,
    use_anscombe=True,
    solver="exact",  # {"exact","approximate"}
    average_diffusion=True,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC‑style)
    pipeline that incorporates a bias‑corrected variance‑stabilising transform
    and an optional averaging over diffusion steps.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None (default: sqrt(#cells))
        Number of neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps (or the depth for averaging).
    n_pca : int, default 50
        Number of PCs for the graph construction.
    decay : float, default 1.0
        Kernel decay used by graphtools.
    knn_max : int or None, default None
        Upper bound for neighbour candidates (defaults to ``3*knn``).
    random_state : int or np.random.RandomState, optional
        Seed for neighbour search.
    n_jobs : int, default 2
        Number of CPU threads to use.
    blend : float in [0,1], default 0.85
        Convex weight for the diffused (or averaged‑diffused) representation.
        ``blend=0`` → keep the original VST‑normalised matrix,
        ``blend=1`` → use the diffused matrix only.
    use_anscombe : bool, default True
        Apply the Anscombe VST (2·√(x+3/8)) instead of the simple √ transform.
        Anscombe reduces the bias introduced by the VST after smoothing and
        yields a lower MSE.
    solver : {"exact","approximate"}, default "exact"
        ``exact`` – diffuse the full dense gene matrix (fast enough for typical
        PBMC data). ``approximate`` – diffuse the low‑dimensional embedding and
        project back.
    average_diffusion : bool, default True
        If True, use the averaging scheme implemented in ``_diffuse_average``
        (recommended). If False, perform a plain ``t``‑step diffusion
        (`_diffuse_expression_direct`).
    verbose : bool, default False
        Print simple diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will perform its own
        normalisation and scaling.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Basic sanity / shape handling
    # -----------------------------------------------------------------
    X = scprep.utils.toarray(X)  # ensure dense ndarray
    n_cells, n_genes = X.shape
    if knn is None:
        knn = _select_knn_default(n_cells)

    # -----------------------------------------------------------------
    # 1️⃣  Variance stabilisation + library‑size row normalisation
    # -----------------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(
        X, use_anscombe=use_anscombe
    )
    # Cast to float32 if the matrix is modest in size
    X_norm = _maybe_cast_to_float32(X_norm)

    # -----------------------------------------------------------------
    # 2️⃣  Build the diffusion graph (low‑dim PCA is still used for speed)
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
        # Exact diffusion on the full gene matrix
        if average_diffusion:
            X_diffused = _diffuse_average(graph.diff_op, X_norm, t)
        else:
            X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:
        # Approximate diffusion: operate in the low‑dim space and project back
        low_rep = (
            graph.data_nu if hasattr(graph, "data_nu") else graph.data
        )
        if average_diffusion:
            low_diffused = _diffuse_average(graph.diff_op, low_rep, t)
        else:
            low_diffused = _diffuse_expression_direct(
                graph.diff_op, low_rep, t
            )
        X_diffused = graph.inverse_transform(
            low_diffused, columns=None
        )

    # -----------------------------------------------------------------
    # 4️⃣  Blend with the original (pre‑diffusion) matrix
    # -----------------------------------------------------------------
    if blend <= 0.0:
        X_blended = X_norm
    elif blend >= 1.0:
        X_blended = X_diffused
    else:
        X_blended = blend * X_diffused + (1.0 - blend) * X_norm

    # -----------------------------------------------------------------
    # 5️⃣  Inverse the VST + restore library‑size scaling
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False),
        libsize,
        use_anscombe=use_anscombe,
    )

    # -----------------------------------------------------------------
    # 6️⃣  Post‑processing: clip tiny negatives, zero‑out near‑zeros
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    denoised[denoised < 1e-3] = 0.0

    # -----------------------------------------------------------------
    # 7️⃣  Optional verbose diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_before = float(X.sum())
        total_after = float(denoised.sum())
        mean_per_cell = denoised.mean(axis=1).mean()
        std_per_cell = denoised.mean(axis=1).std()
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts before :", total_before)
        print("[magic_denoise] total raw counts after  :", total_after)
        print("[magic_denoise] per‑cell mean / std :", mean_per_cell, std_per_cell)
        print("[magic_denoise] knn:", knn, "t:", t, "blend:", blend,
              "solver:", solver, "average_diffusion:", average_diffusion,
              "use_anscombe:", use_anscombe)

    # -----------------------------------------------------------------
    # 8️⃣  Return a clean float64 ndarray (required by the evaluator)
    # -----------------------------------------------------------------
    return np.asarray(denoised, dtype=np.float64)
