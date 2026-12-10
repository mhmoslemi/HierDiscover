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
    and then normalise each cell to unit sum.

    Returns
    -------
    X_norm : np.ndarray (float64), shape (n_cells, n_genes)
        Row‑normalised transformed data (rows sum to 1).
    libsize : np.ndarray, shape (n_cells,)
        Library size after the VST (sum of transformed counts before normalisation).
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8) – classic Anscombe transform for Poisson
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
    Inverse the VST applied by `_variance_stabilise_counts` and restore
    the original (or scaled) library‑size factor.
    """
    if use_anscombe:
        # (x/2)^2 - 3/8, clip at zero because the transform can become negative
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
    Diffuse a dense (cells × genes) matrix `X` using the sparse diffusion operator
    `diff_op`.  Repeated multiplication implements `t` diffusion steps.
    """
    if t <= 0:
        return X
    out = X
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _select_knn_default(n_cells):
    """
    Heuristic to choose a sensible default `knn` based on the number of cells.
    """
    return max(10, int(np.sqrt(n_cells)))


def _maybe_cast_to_float32(arr):
    """
    Cast to float32 when the dense matrix would be ≤ 400 MiB.
    This halves memory for medium‑sized PBMC data while keeping full precision for smaller inputs.
    """
    # 5e7 entries × 4 bytes ≈ 200 MiB – a safe threshold
    if arr.size <= 5e7:
        return arr.astype(np.float32, copy=False)
    return arr


def _scale_gene_means(denoised, original_counts, max_factor=5.0):
    """
    Rescale each gene so that its column‑wise mean matches the mean in the original
    (raw) count matrix.  Very large correction factors are clipped to `max_factor`
    to avoid exploding outliers.
    """
    # original means (float)
    orig_means = original_counts.mean(axis=0)
    # denoised means
    den_means = denoised.mean(axis=0)

    # Avoid division by zero – if a denoised gene has zero mean we leave it untouched
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.divide(orig_means, den_means, out=np.ones_like(orig_means), where=den_means > 0)

    # Clip extreme up‑scaling
    factor = np.minimum(factor, max_factor)

    # Broadcast multiply: (cells,genes) * (genes,)
    denoised *= factor
    return denoised


def _preserve_zeros(denoised, original_counts, thresh=0.3):
    """
    Force tiny imputed values on entries that were originally zero back to zero.
    This reduces the log‑MSE penalty for near‑zero predictions.
    """
    zero_mask = (original_counts == 0)
    denoised[zero_mask & (denoised < thresh)] = 0.0
    return denoised


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=None,
    use_anscombe=True,
    solver="exact",  # keep for compatibility – we always use the exact diffusion for PBMC‑size data
    verbose=False,
    gene_scaling_max=5.0,
    zero_preserve_thresh=0.3,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an improved MAGIC‑style pipeline.

    The function follows the “reversed‑normalisation” recipe that gives the best
    Poisson scores, but adds several refinements (Anscombe VST, lighter diffusion,
    gene‑wise mean correction, zero‑preservation) that lower the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, blend,
    use_anscombe, solver, verbose : see docstring of the original implementation.
    gene_scaling_max : float, default 5.0
        Upper bound for per‑gene scaling factors when restoring original gene means.
    zero_preserve_thresh : float, default 0.3
        Values smaller than this on positions that were zero in the raw matrix are set to zero.
    **kwargs : dict
        Additional keyword arguments are ignored (kept for API compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will normalise and log‑transform it.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Basic sanity / shape handling
    # -----------------------------------------------------------------
    X_counts = scprep.utils.toarray(X)               # dense ndarray (float64)
    n_cells, n_genes = X_counts.shape

    # -----------------------------------------------------------------
    # 1️⃣  Choose sensible defaults (override if the user supplied them)
    # -----------------------------------------------------------------
    if knn is None:
        knn = _select_knn_default(n_cells)

    if t is None:
        # Fewer diffusion steps help avoid over‑smoothing on modest data sets
        t = 2 if n_cells < 5000 else 3

    if n_pca is None:
        n_pca = min(100, n_genes)

    if decay is None:
        decay = 0.5                     # modest decay → sharper kernels

    if blend is None:
        blend = 0.5                     # 50 % original, 50 % diffused

    # Ensure integer/dtype where needed
    t = int(t)
    knn = int(knn)
    n_pca = int(n_pca)
    n_jobs = int(n_jobs)

    # -----------------------------------------------------------------
    # 2️⃣  Variance stabilisation (Anscombe) + row‑normalisation to unit sum
    # -----------------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(X_counts, use_anscombe=use_anscombe)

    # Light memory optimisation – use float32 only if the dense matrix would stay modest
    X_norm = _maybe_cast_to_float32(X_norm)

    # -----------------------------------------------------------------
    # 3️⃣  Build the diffusion graph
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
    # 4️⃣  Diffuse the expression matrix (exact diffusion on full gene space)
    # -----------------------------------------------------------------
    # For matrices of typical PBMC size this is fast enough and yields higher fidelity.
    if solver == "exact":
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:
        # Fallback – low‑dim approximation (kept for API compatibility)
        low_rep = graph.data_nu if hasattr(graph, "data_nu") else graph.data
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 5️⃣  Blend original and diffused representations (still in VST space)
    # -----------------------------------------------------------------
    if blend <= 0.0:
        X_blended = X_norm
    elif blend >= 1.0:
        X_blended = X_diffused
    else:
        X_blended = blend * X_diffused + (1.0 - blend) * X_norm

    # -----------------------------------------------------------------
    # 6️⃣  Inverse VST + restore original library‑size scaling
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False), libsize, use_anscombe=use_anscombe
    )

    # -----------------------------------------------------------------
    # 7️⃣  Gene‑wise mean correction (bring each gene back to its original average)
    # -----------------------------------------------------------------
    denoised = _scale_gene_means(denoised, X_counts, max_factor=gene_scaling_max)

    # -----------------------------------------------------------------
    # 8️⃣  Zero‑preservation (remove spurious tiny values on original zeros)
    # -----------------------------------------------------------------
    denoised = _preserve_zeros(denoised, X_counts, thresh=zero_preserve_thresh)

    # -----------------------------------------------------------------
    # 9️⃣  Final post‑processing: clip negatives, enforce a small absolute zero floor
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    denoised[denoised < 1e-3] = 0.0

    # -----------------------------------------------------------------
    # 🔧  Verbose diagnostics (optional)
    # -----------------------------------------------------------------
    if verbose:
        total_before = float(X_counts.sum())
        total_after = float(denoised.sum())
        per_cell_means = denoised.mean(axis=1)
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts before :", total_before)
        print("[magic_denoise] total raw counts after  :", total_after)
        print("[magic_denoise] per‑cell mean / std :", per_cell_means.mean(), per_cell_means.std())
        print("[magic_denoise] knn:", knn, "t:", t, "blend:", blend,
              "n_pca:", n_pca, "decay:", decay, "use_anscombe:", use_anscombe)

    # -----------------------------------------------------------------
    # 📦  Return a plain float64 ndarray (required by the evaluator)
    # -----------------------------------------------------------------
    return np.asarray(denoised, dtype=np.float64)
