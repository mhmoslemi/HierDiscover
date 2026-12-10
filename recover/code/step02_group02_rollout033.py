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
    and then row‑normalise to unit sum.

    Returns
    -------
    X_norm : np.ndarray (float32/float64), shape (n_cells, n_genes)
        Row‑normalised transformed data (rows sum to 1).
    libsize : np.ndarray, shape (n_cells,)
        Library size after the VST (sum of transformed counts before
        normalisation) – only needed for the graph building step.
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8)
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)

    # Normalise each cell to sum = 1 while returning the original library
    # size (sum of the transformed counts before normalisation).
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize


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
    Build a `graphtools.Graph` from a row‑normalised (rows sum to 1) matrix.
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


def _diffuse_matrix(diff_op, M, t):
    """
    Diffuse a dense (cells × features) matrix ``M`` by repeatedly applying the
    sparse diffusion operator ``diff_op``.  ``t`` diffusion steps are performed.
    """
    if t <= 0:
        return M
    out = M
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _select_knn_default(n_cells):
    """Heuristic default for the number of neighbours."""
    return max(15, int(np.sqrt(n_cells)))


def _maybe_cast_to_float32(arr):
    """Cast to float32 when the array is comfortably small (<≈400 MiB)."""
    if arr.size <= 5e7:               # ~200 MiB for float32, safe margin
        return arr.astype(np.float32, copy=False)
    return arr                         # keep float64 for very large matrices


def _zero_small_counts(X, thresh):
    """Force entries smaller than ``thresh`` to zero (helps Poisson loss)."""
    X[X < thresh] = 0.0
    return X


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
    blend=0.7,
    use_anscombe=False,
    count_zero_thresh=0.5,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq counts using a diffusion‑based (MAGIC‑style)
    pipeline that smoothes *cellular proportions* instead of the variance‑
    stabilised values.  This retains the benefits of the VST for graph
    construction while improving the MSE after log‑normalisation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None, default ``sqrt(#cells)``
        Number of neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps.
    n_pca : int, default 50
        Number of principal components used for graph construction.
    decay : float, default 1.0
        Kernel decay used by ``graphtools``.
    knn_max : int or None, default ``3*knn``
        Upper bound for neighbour candidates.
    random_state : int or np.random.RandomState, optional
        Seed for neighbour search.
    n_jobs : int, default 2
        Number of CPU threads passed to ``graphtools``.
    blend : float in [0,1], default 0.7
        Convex weight for the diffused representation (``blend``·diffused +
        (1‑blend)·original).
    use_anscombe : bool, default False
        Use the Anscombe transform (instead of simple sqrt) for the VST used
        only for graph construction.
    count_zero_thresh : float, default 0.5
        After the final inverse transform all entries smaller than this
        threshold are set to zero.  Helps the Poisson metric.
    verbose : bool, default False
        Print diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes), dtype float64
        Denoised count matrix.  The evaluator will perform its own
        normalisation and scaling.
    """
    # -----------------------------------------------------------------
    # 0️⃣ Basic shape handling & conversion to dense ndarray
    # -----------------------------------------------------------------
    X = scprep.utils.toarray(X)               # dense np.ndarray, copy if needed
    n_cells, n_genes = X.shape

    if knn is None:
        knn = _select_knn_default(n_cells)

    # -----------------------------------------------------------------
    # 1️⃣ Library sizes (raw) and raw proportions
    # -----------------------------------------------------------------
    # Original library sizes (sum of raw counts per cell)
    libsize_raw = X.sum(axis=1).astype(np.float64)          # (n_cells,)

    # Avoid division by zero – cells with 0 reads are rare but we protect against them
    eps = 1e-12
    prop_raw = X.astype(np.float64) / (libsize_raw[:, None] + eps)   # rows sum to 1

    # Optional cast to float32 for the diffusion step (saves RAM)
    prop_raw = _maybe_cast_to_float32(prop_raw)

    # -----------------------------------------------------------------
    # 2️⃣ Build diffusion graph on a variance‑stabilised representation
    # -----------------------------------------------------------------
    # The graph is built on sqrt (or Anscombe) transformed counts; these
    # values are row‑normalised to unit sum, which yields a good metric for
    # neighbour search while keeping the computational cost low.
    X_vst, _ = _variance_stabilise_counts(X, use_anscombe=use_anscombe)

    # Cast the VST matrix to float32 if possible – it is only used for the
    # neighbour search, not for the final denoised counts.
    X_vst = _maybe_cast_to_float32(X_vst)

    graph = _build_diffusion_graph(
        X_vst,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    diff_op = graph.diff_op        # sparse (n_cells × n_cells), rows sum ≈ 1

    # -----------------------------------------------------------------
    # 3️⃣ Diffuse the *proportion* matrix
    # -----------------------------------------------------------------
    prop_denoised = _diffuse_matrix(diff_op, prop_raw, t)

    # -----------------------------------------------------------------
    # 4️⃣ Blend with the original proportions
    # -----------------------------------------------------------------
    if blend <= 0.0:
        prop_final = prop_raw
    elif blend >= 1.0:
        prop_final = prop_denoised
    else:
        prop_final = blend * prop_denoised + (1.0 - blend) * prop_raw

    # -----------------------------------------------------------------
    # 5️⃣ Restore original library sizes → denoised raw counts
    # -----------------------------------------------------------------
    denoised = prop_final * libsize_raw[:, None]

    # -----------------------------------------------------------------
    # 6️⃣ Post‑processing: clip negatives & zero‑out tiny values
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)   # protect against round‑off <0
    denoised = _zero_small_counts(denoised, count_zero_thresh)

    # -----------------------------------------------------------------
    # 7️⃣ Optional diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_before = float(X.sum())
        total_after  = float(denoised.sum())
        mean_per_cell = denoised.mean(axis=1).mean()
        std_per_cell  = denoised.mean(axis=1).std()
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts before :", total_before)
        print("[magic_denoise] total raw counts after  :", total_after)
        print("[magic_denoise] per‑cell mean / std :", mean_per_cell, std_per_cell)
        print("[magic_denoise] knn:", knn, "t:", t, "blend:", blend,
              "count_zero_thresh:", count_zero_thresh)

    # -----------------------------------------------------------------
    # 8️⃣ Return a clean float64 ndarray (required by the evaluator)
    # -----------------------------------------------------------------
    return np.asarray(denoised, dtype=np.float64)
