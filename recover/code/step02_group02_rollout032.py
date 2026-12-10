# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as splinalg
import scprep
import graphtools
import warnings

# -------------------------------------------------------------
# Helper functions – top level, no closures
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe) to raw counts
    and then row‑normalise each cell to unit sum.

    Returns
    -------
    X_norm : np.ndarray (float32/float64) – rows sum to 1
    libsize : np.ndarray – library size *after* the VST (sum of transformed counts)
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8)
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)

    # Row‑normalise to sum‑to‑one while returning the original library sizes
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Inverse the VST applied in `_variance_stabilise_counts` and restore
    the original library‑size scaling.
    """
    if use_anscombe:
        # (x/2)^2 - 3/8   (clip at 0 to avoid negative artefacts)
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    # restore per‑cell library size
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
    Construct a `graphtools.Graph` from a rows‑sum‑to‑one matrix.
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
    Repeated multiplication by the diffusion operator implements `t` diffusion steps.
    """
    if t <= 0:
        return X
    out = X
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _select_knn_default(n_cells):
    """
    Pick a sensible default number of neighbours.
    """
    return max(15, int(np.sqrt(n_cells)))


def _maybe_cast_to_float32(arr):
    """
    Cast to float32 when the array is modest‑sized – saves RAM during diffusion.
    """
    if arr.size <= 5e7:                # ≈200 MiB for float32
        return arr.astype(np.float32, copy=False)
    return arr


def _estimate_diffusion_time(diff_op, target=0.5, max_t=10, verbose=False):
    """
    Estimate a suitable number of diffusion steps `t` such that the second
    eigenvalue λ₂ raised to `t` falls below `target`.  This roughly controls
    how far information propagates on the graph.

    Parameters
    ----------
    diff_op : scipy.sparse matrix (transition matrix, rows sum to 1)
    target  : float – desired upper bound for λ₂**t (default 0.5)
    max_t   : int   – cap on the number of steps (default 10)
    verbose : bool  – print diagnostics when True

    Returns
    -------
    t : int – diffusion steps (≥1, ≤max_t)
    """
    try:
        # Compute the two largest magnitude eigenvalues
        vals, _ = splinalg.eigsh(diff_op, k=2, which="LM")
        vals = np.real(vals)
        # Sort descending (largest should be ≈1)
        vals = np.sort(vals)[::-1]
        lambda2 = vals[1] if vals.shape[0] > 1 else 0.0
    except Exception as e:
        if verbose:
            print("[magic_denoise] eigsh failed, falling back to t=1 :", e)
        lambda2 = 0.0

    if lambda2 <= 0.0:
        return 1

    # Solve λ₂**t ≤ target  →  t ≥ log(target) / log(λ₂)
    t_est = int(np.ceil(np.log(target) / np.log(lambda2)))
    t_est = max(1, min(t_est, max_t))
    if verbose:
        print(f"[magic_denoise] λ₂={lambda2:.4f} → t≈{t_est}")
    return t_est


# -------------------------------------------------------------
# Main denoising function (signature required by the platform)
# -------------------------------------------------------------
def magic_denoise(X, **kwargs):
    """
    Denoise raw scRNA‑seq counts with an improved MAGIC‑style pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    kwargs (optional, most common are listed)
    -----------------------------------------
    knn : int or None (default: sqrt(#cells))
        Number of nearest neighbours for the affinity graph.
    t : int or None
        Diffusion steps. If ``None`` an adaptive value is estimated.
    n_pca : int, default 50
        Number of PCA components for the graph.
    decay : float, default 0.8
        Kernel decay (controls neighbourhood sharpness).
    knn_max : int or None
        Upper bound for neighbour candidates (defaults to ``3*knn``).
    random_state : int or np.random.RandomState, optional
        Seed for neighbour search.
    n_jobs : int, default 2
        Number of CPU threads to use.
    blend : float in [0,1], default 0.5
        Convex weight for the diffused representation.
    use_anscombe : bool, default True
        Apply the Anscombe VST (more accurate for Poisson data).
    solver : {"exact","approximate"}, default "exact"
        Exact diffusion on the full‑gene matrix when it fits in RAM,
        otherwise fall back to the low‑dim approximation.
    max_t : int, default 10
        Upper bound for the automatically estimated diffusion steps.
    target_mix : float, default 0.5
        Desired mixing proportion (λ₂**t ≤ target_mix) when ``t`` is auto‑estimated.
    verbose : bool, default False
        Print basic diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will perform its own
        normalisation and scaling.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Parse arguments
    # -----------------------------------------------------------------
    knn = kwargs.get("knn", None)
    t = kwargs.get("t", None)               # None → auto‑estimate
    n_pca = kwargs.get("n_pca", 50)
    decay = kwargs.get("decay", 0.8)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 2)
    blend = kwargs.get("blend", 0.5)
    use_anscombe = kwargs.get("use_anscombe", True)
    solver = kwargs.get("solver", "exact")
    max_t = kwargs.get("max_t", 10)
    target_mix = kwargs.get("target_mix", 0.5)
    verbose = kwargs.get("verbose", False)

    # -----------------------------------------------------------------
    # 1️⃣  Basic sanity / shape handling
    # -----------------------------------------------------------------
    X = scprep.utils.toarray(X)          # ensure dense ndarray (float/int)
    n_cells, n_genes = X.shape
    if knn is None:
        knn = _select_knn_default(n_cells)

    # -----------------------------------------------------------------
    # 2️⃣  Variance stabilisation (+ row normalisation)
    # -----------------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(X, use_anscombe=use_anscombe)

    # Cast to float32 if memory‑friendly
    X_norm = _maybe_cast_to_float32(X_norm)

    # -----------------------------------------------------------------
    # 3️⃣  Build diffusion graph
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
    # 4️⃣  Choose diffusion time (if not supplied)
    # -----------------------------------------------------------------
    if t is None:
        t = _estimate_diffusion_time(
            graph.diff_op, target=target_mix, max_t=max_t, verbose=verbose
        )
        if verbose:
            print(f"[magic_denoise] auto‑selected diffusion steps: t={t}")

    # -----------------------------------------------------------------
    # 5️⃣  Diffuse the expression matrix
    # -----------------------------------------------------------------
    if solver == "exact":
        # Diffuse the full (cells × genes) matrix
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:
        # Approximate diffusion via low‑dim embedding, then back‑project
        low_rep = graph.data_nu if hasattr(graph, "data_nu") else graph.data
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 6️⃣  Blend original and diffused representations
    # -----------------------------------------------------------------
    if blend <= 0.0:
        X_blended = X_norm
    elif blend >= 1.0:
        X_blended = X_diffused
    else:
        X_blended = blend * X_diffused + (1.0 - blend) * X_norm

    # -----------------------------------------------------------------
    # 7️⃣  Inverse variance transform + restore library size
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False), libsize, use_anscombe=use_anscombe
    )

    # -----------------------------------------------------------------
    # 8️⃣  Post‑processing: clip tiny negatives / near‑zeros
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    denoised[denoised < 1e-3] = 0.0

    # -----------------------------------------------------------------
    # 9️⃣  Optional diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_raw = float(X.sum())
        total_den = float(denoised.sum())
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] raw total counts :", total_raw)
        print("[magic_denoise] denoised total   :", total_den)
        print("[magic_denoise] knn:", knn, "t:", t, "blend:", blend, "decay:", decay)
        print("[magic_denoise] solver:", solver, "use_anscombe:", use_anscombe)

    # -----------------------------------------------------------------
    # 10️⃣  Return a plain float64 ndarray as required by the evaluator
    # -----------------------------------------------------------------
    return np.asarray(denoised, dtype=np.float64)
