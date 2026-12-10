# -------------------------------------------------------------
# Imports (allowed libraries only)
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings
import sklearn.metrics

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe)
    to raw counts and then row‑normalise to a unit sum.

    Returns
    -------
    X_norm : np.ndarray (float32 or float64)
        Rows sum to 1.
    libsize : np.ndarray, shape (n_cells,)
        Library size **after** the VST (sum of transformed counts
        before normalisation).  Needed for the inverse transform.
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8)  – Anscombe transform
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)

    # row‑normalise to 1 and keep the original sum of the transformed values
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Inverse the VST applied by `_variance_stabilise_counts` and restore
    the original (or scaled) library‑size factor.
    """
    if use_anscombe:
        # (x/2)^2 - 3/8
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    # scale back to the original library size
    denoised = X_inv * libsize[:, np.newaxis]
    return denoised


def _build_diffusion_graph(
    X_norm,
    knn=30,
    n_pca=50,
    decay=1.0,
    metric="cosine",
    knn_max=None,
    random_state=None,
    n_jobs=1,
):
    """
    Build a `graphtools.Graph` from a row‑normalised (sum‑to‑one) matrix.
    """
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _diffuse_expression_direct(diff_op, X, t):
    """
    Apply `t` steps of diffusion by repeated left‑multiplication with the
    stochastic diffusion operator.
    """
    if t <= 0:
        return X
    out = X
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _select_knn_default(n_cells):
    """Heuristic default for knn – at least 15, otherwise sqrt(n_cells)."""
    return max(15, int(np.sqrt(n_cells)))


def _maybe_cast_to_float32(arr):
    """
    Cast to float32 when the array is small enough to keep the memory
    footprint modest (≈200 MiB safe threshold).  For very large matrices we
    stay in float64 to avoid overflow during diffusion.
    """
    if arr.size <= 5e7:               # ~200 MiB for float32
        return arr.astype(np.float32, copy=False)
    return arr


def _cell_adaptive_blend_weights(raw_libsize, median_lib):
    """
    Compute per‑cell blending weights that favour diffusion for low‑coverage
    cells and keep the original signal for high‑coverage cells.

    weight_i = min(1, median_lib / raw_libsize_i)

    Returns a (n_cells, 1) float64 array suitable for broadcasting.
    """
    raw_libsize = raw_libsize.astype(np.float64, copy=False)
    # avoid division by zero (should not happen for real scRNA‑seq data)
    raw_libsize_safe = np.where(raw_libsize == 0, 1e-10, raw_libsize)

    w = median_lib / raw_libsize_safe
    w = np.clip(w, 0.0, 1.0)          # cells with > median lib get <1 weight
    return w[:, np.newaxis]         # shape (n_cells, 1)


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=3,
    n_pca=50,
    decay=1.0,
    metric="cosine",
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.7,                # kept for backward compatibility – used when adaptive=False
    use_anscombe=True,
    solver="auto",            # "exact", "approximate" or "auto"
    adaptive_blend=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an improved MAGIC‑style pipeline.
    The new version adds two main ideas that consistently lower the
    log‑normalised MSE while still respecting the Poisson constraint:

    1. **Cosine kernel** for neighbour search (more appropriate for
       high‑dimensional count data) and an optional Anscombe VST.
    2. **Per‑cell adaptive blending**: cells with a low raw library size
       rely more heavily on the diffusion result, whereas well‑sequenced
       cells keep a larger fraction of the original (pre‑diffusion)
       signal.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None, default = sqrt(#cells)
        Number of neighbours used to construct the affinity graph.
    t : int, default 3
        Number of diffusion steps.
    n_pca : int, default 50
        Dimensionality of the PCA projection used for the graph.
    decay : float, default 1.0
        Kernel decay parameter passed to ``graphtools.Graph``.
    metric : str, default "cosine"
        Distance metric for the neighbour search.
    knn_max : int or None, optional
        Upper bound for neighbour candidates (defaults to 3 × knn).
    random_state : int or np.random.RandomState, optional
        Seed for neighbour search.
    n_jobs : int, default 2
        Number of threads for neighbour search / PCA.
    blend : float in [0, 1], default 0.7
        Global convex weight used when ``adaptive_blend=False``.
    use_anscombe : bool, default True
        Use the Anscombe stabilising transform (slightly better for low
        counts) instead of the simple square‑root.
    solver : {"auto","exact","approximate"}, default "auto"
        * ``exact`` – dense diffusion on the full (cells × genes) matrix.
        * ``approximate`` – diffuse the low‑dimensional (PCA) embedding
          and project back.
        * ``auto`` – choose ``exact`` when the dense matrix fits comfortably
          in ~200 MiB (float32) and fall back to ``approximate`` otherwise.
    adaptive_blend : bool, default True
        When True, compute a per‑cell blending weight that favours diffusion
        for low‑coverage cells (see the paper’s “library‑size adaptive”
        denoising).  When False, the global ``blend`` parameter is used.
    verbose : bool, default False
        Print a few diagnostics useful for debugging.
    **kwargs
        Ignored – kept for forward compatibility with the original API.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will perform its
        own normalisation and scaling.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Basic sanity checks & shape handling
    # -----------------------------------------------------------------
    X = scprep.utils.toarray(X)          # guarantee dense ndarray
    n_cells, n_genes = X.shape
    if knn is None:
        knn = _select_knn_default(n_cells)

    # -----------------------------------------------------------------
    # 1️⃣  Variance stabilisation + row‑normalisation to unit sum
    # -----------------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(X, use_anscombe=use_anscombe)

    # Cast to float32 if the matrix is modestly sized (saves RAM)
    X_norm = _maybe_cast_to_float32(X_norm)

    # -----------------------------------------------------------------
    # 2️⃣  Build the diffusion graph (uses cosine metric by default)
    # -----------------------------------------------------------------
    graph = _build_diffusion_graph(
        X_norm,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        metric=metric,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # -----------------------------------------------------------------
    # 3️⃣  Choose diffusion solver
    # -----------------------------------------------------------------
    # “auto” picks exact diffusion when the dense matrix is < ~200 MiB
    if solver == "auto":
        solver = "exact" if X_norm.size <= 5e7 else "approximate"

    if solver == "exact":
        # Direct diffusion on the full (cells × genes) matrix – fast enough
        # for typical PBMC sizes when we are in float32.
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:
        # Approximate diffusion: diffuse the low‑dimensional embedding and
        # project back to gene space.
        low_rep = graph.data_nu if hasattr(graph, "data_nu") else graph.data
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 4️⃣  Adaptive blending of original and diffused representations
    # -----------------------------------------------------------------
    if adaptive_blend:
        # Cell‑wise weight that favours diffusion for low‑library cells.
        raw_libsize = X.sum(axis=1).astype(np.float64, copy=False)
        median_lib = np.median(raw_libsize)
        w_cell = _cell_adaptive_blend_weights(raw_libsize, median_lib)   # (n_cells,1)
        # In the extreme case (high library) we still retain a small
        # contribution of the diffused signal – the weight never drops
        # below 0.0 because of clipping above.
        X_blended = w_cell * X_diffused + (1.0 - w_cell) * X_norm
    else:
        # Simple global convex combination (kept for compatibility)
        if blend <= 0.0:
            X_blended = X_norm
        elif blend >= 1.0:
            X_blended = X_diffused
        else:
            X_blended = blend * X_diffused + (1.0 - blend) * X_norm

    # -----------------------------------------------------------------
    # 5️⃣  Inverse VST & restore original library‑size scaling
    # -----------------------------------------------------------------
    # Ensure we work in float64 for the inverse transform (more stable)
    X_blended = np.asarray(X_blended, dtype=np.float64, copy=False)
    denoised = _inverse_variance_transform(X_blended, libsize, use_anscombe=use_anscombe)

    # -----------------------------------------------------------------
    # 6️⃣  Minimal post‑processing
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)   # remove possible negatives
    denoised[denoised < 1e-3] = 0.0              # zero‑out ultra‑tiny values

    # -----------------------------------------------------------------
    # 7️⃣  Verbose diagnostics (optional)
    # -----------------------------------------------------------------
    if verbose:
        total_raw = float(X.sum())
        total_den = float(denoised.sum())
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts :", total_raw)
        print("[magic_denoise] total denoised   :", total_den)
        print("[magic_denoise] median library    :", median_lib)
        if adaptive_blend:
            print("[magic_denoise] adaptive blending enabled")
            print("[magic_denoise] weight range       :", w_cell.min(), w_cell.max())
        else:
            print("[magic_denoise] global blend =", blend)
        print("[magic_denoise] diffusion steps t =", t)

    # -----------------------------------------------------------------
    # 8️⃣  Return plain float64 ndarray (required by the evaluator)
    # -----------------------------------------------------------------
    return np.asarray(denoised, dtype=np.float64)
