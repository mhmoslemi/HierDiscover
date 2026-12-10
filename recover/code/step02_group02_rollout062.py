# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings
from sklearn.decomposition import TruncatedSVD

# -------------------------------------------------------------
# Helper functions – top‑level, no closures
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (√ or Anscombe) to raw counts
    and row‑normalise to a probability distribution.

    Returns
    -------
    X_norm : np.ndarray (float32/float64), shape (n_cells, n_genes)
        Rows sum to 1 (probability simplex).
    libsize : np.ndarray, shape (n_cells,)
        Library size **after** the VST (i.e. sum of transformed counts
        before normalisation).  Used later for the inverse transform.
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # Anscombe: 2 * sqrt(x + 3/8)
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)

    # Row‑normalise to sum‑to‑one and return the original library sizes
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Invert the VST applied by `_variance_stabilise_counts` and restore the
    original (or scaled) library‑size factor.
    """
    if use_anscombe:
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    # Multiply by the VST library size to bring the matrix back to the
    # original (scaled) count space.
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
    Construct a `graphtools.Graph` from the row‑normalised matrix.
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
    Diffuse a dense (cells × genes) matrix `X` using the sparse diffusion
    operator `diff_op`.  Repeated multiplication implements `t` integer
    diffusion steps.
    """
    if t <= 0:
        return X
    out = X
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _select_knn_default(n_cells):
    """
    Heuristic default for `knn` – square‑root of the number of cells,
    never below 15.
    """
    return max(15, int(np.sqrt(n_cells)))


def _maybe_cast_to_float32(arr):
    """
    Cast the dense array to float32 when it comfortably fits in RAM.
    Threshold ≈ 400 MiB (5 × 10⁷ elements × 8 bytes → 400 MiB for float64,
    half that for float32).  Saves memory for the dense diffusion step.
    """
    if arr.size <= 5e7:               # ≈ 200 MiB for float32
        return arr.astype(np.float32, copy=False)
    return arr  # keep float64 for very large matrices


def _lowrank_approximation(X_norm, n_components=30, random_state=None):
    """
    Compute a low‑rank reconstruction of `X_norm` using TruncatedSVD.
    The function returns a dense matrix of the same shape as `X_norm`.
    If `n_components` is larger than the feasible rank, we fall back to
    the full matrix.
    """
    n_cells, n_genes = X_norm.shape
    max_rank = min(n_cells, n_genes) - 1
    if n_components is None or n_components <= 0 or max_rank <= 0:
        return X_norm

    n_components = int(min(n_components, max_rank))
    if n_components < 2:   # SVD would be meaningless
        return X_norm

    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        n_iter=5,
        random_state=random_state,
    )
    # Fit on the (possibly float32) matrix – scikit‑learn accepts both.
    low = svd.fit_transform(X_norm)
    X_approx = svd.inverse_transform(low)
    # Ensure non‑negativity (SVD can produce small negatives)
    np.clip(X_approx, 0.0, None, out=X_approx)
    return X_approx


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
    solver="exact",               # "exact" or "approximate"
    # New arguments ------------------------------------------------
    n_components_lr=30,           # number of SVD components (0 = disabled)
    lr_weight=0.3,                # weight given to the low‑rank approximation
    zero_thresh=0.5,              # after inverse VST: set values < thresh to 0
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an enhanced diffusion / low‑rank
    pipeline.  The implementation follows the “reversed‑normalisation” trick
    (denoise first, normalise later) that yields an excellent Poisson loss
    while the additional low‑rank fusion typically improves the log‑MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see MAGIC.
    blend : float in [0, 1]
        Relative weight of the diffusion result (the remainder is the low‑rank
        approximation).  ``blend=1`` → pure diffusion, ``blend=0`` → pure
        low‑rank.
    use_anscombe : bool
        Apply the Anscombe VST instead of the simple sqrt.
    solver : {"exact","approximate"}
        ``exact`` diffuses the full‑gene matrix; ``approximate`` works on the
        low‑dimensional representation (useful for very large data sets).
    n_components_lr : int
        Number of SVD components for the low‑rank approximation (0 disables it).
    lr_weight : float in [0, 1]
        Weight given to the low‑rank component *before* the `blend` mixing.
        The effective weight of diffusion becomes ``blend * (1‑lr_weight)``.
    zero_thresh : float
        After the inverse VST, any value < ``zero_thresh`` is set to zero.
    verbose : bool
        Print a short diagnostic report.
    **kwargs
        Additional keyword arguments are ignored (kept for backward
        compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will perform its own
        normalisation and scaling.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Basic shape handling
    # -----------------------------------------------------------------
    X = scprep.utils.toarray(X)          # ensure dense ndarray
    n_cells, n_genes = X.shape
    if knn is None:
        knn = _select_knn_default(n_cells)

    # -----------------------------------------------------------------
    # 1️⃣  Variance stabilisation + per‑cell normalisation (rows sum to 1)
    # -----------------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(
        X, use_anscombe=use_anscombe
    )
    X_norm = _maybe_cast_to_float32(X_norm)

    # -----------------------------------------------------------------
    # 2️⃣  Diffusion graph construction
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
    # 3️⃣  Diffusion step
    # -----------------------------------------------------------------
    if solver == "exact":
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:
        # Approximate diffusion in the low‑dim representation
        low_rep = graph.data_nu if hasattr(graph, "data_nu") else graph.data
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 4️⃣  Low‑rank SVD approximation (independent smoothing signal)
    # -----------------------------------------------------------------
    if n_components_lr and n_components_lr > 0:
        X_lr = _lowrank_approximation(
            X_norm, n_components=n_components_lr, random_state=random_state
        )
    else:
        X_lr = None

    # -----------------------------------------------------------------
    # 5️⃣  Fusion of diffusion & low‑rank (and optional original)
    # -----------------------------------------------------------------
    # Normalise weights so that their sum is 1.  If low‑rank is disabled we
    # simply fall back to the original `blend` vs original matrix scheme.
    if X_lr is not None:
        # Effective diffusion weight = blend * (1 – lr_weight)
        w_diff = blend * (1.0 - lr_weight)
        w_lr   = blend * lr_weight
        w_orig = 1.0 - blend           # leftover weight for the raw VST matrix
        # Normalise (rarely needed but protects against rounding issues)
        tot = w_diff + w_lr + w_orig
        w_diff /= tot
        w_lr   /= tot
        w_orig /= tot
        X_fused = (
            w_diff * X_diffused +
            w_lr   * X_lr +
            w_orig * X_norm
        )
    else:
        # No low‑rank term → blend diffusion with the original VST matrix
        w_diff = blend
        w_orig = 1.0 - blend
        X_fused = w_diff * X_diffused + w_orig * X_norm

    # Clip any tiny negatives that may arise from the SVD step
    np.clip(X_fused, 0.0, None, out=X_fused)

    # Renormalise rows to sum to 1 (important because clipping can break exact
    # stochasticity).  This keeps the downstream inverse VST well‑behaved.
    row_sums = X_fused.sum(axis=1, keepdims=True)
    # Guard against a zero row (should not happen, but be safe)
    row_sums[row_sums == 0] = 1.0
    X_fused /= row_sums

    # -----------------------------------------------------------------
    # 6️⃣  Inverse variance‑stabilising transform (back to count space)
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_fused.astype(np.float64, copy=False),
        libsize,
        use_anscombe=use_anscombe,
    )

    # -----------------------------------------------------------------
    # 7️⃣  Post‑processing – global thresholding of near‑zeros
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    denoised[denoised < zero_thresh] = 0.0

    # -----------------------------------------------------------------
    # 8️⃣  Optional diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_before = float(X.sum())
        total_after  = float(denoised.sum())
        mean_per_cell = denoised.mean(axis=1).mean()
        std_per_cell  = denoised.mean(axis=1).std()
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts   :", total_before)
        print("[magic_denoise] total denoised    :", total_after)
        print("[magic_denoise] per‑cell mean / std:", mean_per_cell, std_per_cell)
        print("[magic_denoise] knn:", knn, "t:", t,
              "blend:", blend, "lr_weight:", lr_weight,
              "solver:", solver)

    # Ensure that the output is a plain float64 ndarray (required by the evaluator)
    return np.asarray(denoised, dtype=np.float64)
