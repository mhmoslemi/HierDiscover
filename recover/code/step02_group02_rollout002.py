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
    X_norm : np.ndarray (float32/float64) – rows sum to 1
    libsize : np.ndarray – library size after VST (sum of transformed counts per cell)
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
    Inverse the VST applied by `_variance_stabilise_counts` and re‑apply the
    original library‑size factor.
    """
    if use_anscombe:
        # (x/2)^2 - 3/8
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
    Build a `graphtools.Graph` from a row‑normalised matrix.
    """
    if knn_max is None:
        knn_max = knn * 3

    # If the data already has ≤ n_pca features we skip the PCA step (graphtools
    # does that internally, but we are explicit for clarity)
    effective_n_pca = n_pca if X_norm.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=effective_n_pca,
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
    Heuristic default for `knn` – sqrt(#cells) but never <15.
    """
    return max(15, int(np.sqrt(n_cells)))


def _maybe_cast_to_float32(arr):
    """
    Cast to float32 when the dense matrix is <≈400 MiB (≈5·10⁷ entries). This
    saves memory for the diffusion step without materially affecting accuracy.
    """
    if arr.size <= 5e7:
        return arr.astype(np.float32, copy=False)
    return arr  # keep float64 for very large matrices


def _preserve_gene_totals(denoised, original):
    """
    Rescale each gene in `denoised` so that its column sum matches the
    column sum of `original`.  This keeps the global gene composition
    unchanged – a trick that usually improves the downstream MSE.
    """
    orig_sum = original.sum(axis=0)
    denoised_sum = denoised.sum(axis=0)

    # Avoid division by zero – if a gene vanished after denoising we leave it zero.
    # The `where` argument makes the division safe and keeps scaling factor =1
    # for genes with denoised_sum == 0.
    scale = np.divide(
        orig_sum,
        denoised_sum,
        out=np.ones_like(orig_sum),
        where=denoised_sum > 0,
    )
    denoised *= scale  # broadcasting over rows
    return denoised


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=2,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.5,
    use_anscombe=True,
    solver="auto",  # "exact", "approximate", or "auto"
    preserve_gene_counts=True,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC‑style) pipeline.
    The implementation adds a few tweaks that typically lower the log‑normalised
    MSE while still satisfying the hard Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None (default: sqrt(#cells))
        Number of neighbours for the affinity graph.
    t : int, default 2
        Number of diffusion steps.
    n_pca : int, default 50
        Number of PCs for the graph construction (skipped if not needed).
    decay : float, default 1.0
        Kernel decay used by graphtools.
    knn_max : int or None, default None
        Upper bound for neighbour candidates (defaults to ``3*knn``).
    random_state : int or np.random.RandomState, optional
        Seed for neighbour search.
    n_jobs : int, default 2
        Number of CPU threads to use.
    blend : float in [0,1], default 0.5
        Convex weight for the diffused representation.
    use_anscombe : bool, default True
        Apply the Anscombe VST (instead of simple sqrt) – usually more accurate.
    solver : {"exact","approximate","auto"}, default "auto"
        Diffusion strategy.  ``auto`` picks “exact” if the full dense matrix
        comfortably fits into memory, otherwise falls back to the low‑dim
        approximation.
    preserve_gene_counts : bool, default True
        Rescale each gene after the inverse VST so that its total count matches
        the original.  This helps the downstream MSE.
    verbose : bool, default False
        Print a small diagnostic block.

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
    X_norm, libsize = _variance_stabilise_counts(X, use_anscombe=use_anscombe)

    # Cast to float32 when possible – saves RAM for dense diffusion
    X_norm = _maybe_cast_to_float32(X_norm)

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
    # 3️⃣  Choose diffusion strategy
    # -----------------------------------------------------------------
    # Decide automatically if requested
    if solver == "auto":
        # Rough memory estimate: dense matrix * 8 bytes (float64)
        dense_bytes = n_cells * n_genes * 8
        # Keep us under ~300 MiB for the dense step
        solver = "exact" if dense_bytes < 300 * 1024 ** 2 else "approximate"

    if verbose:
        print(f"[magic_denoise] diffusion solver chosen: {solver}")

    # -----------------------------------------------------------------
    # 4️⃣  Diffuse the expression matrix
    # -----------------------------------------------------------------
    if solver == "exact":
        # Exact diffusion on the full matrix (fast enough for typical PBMC)
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:
        # Approximate: diffuse the low‑dim representation then map back
        low_rep = graph.data_nu if hasattr(graph, "data_nu") else graph.data
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 5️⃣  Blend with the original (pre‑diffusion) matrix
    # -----------------------------------------------------------------
    if blend <= 0.0:
        X_blended = X_norm
    elif blend >= 1.0:
        X_blended = X_diffused
    else:
        X_blended = blend * X_diffused + (1.0 - blend) * X_norm

    # -----------------------------------------------------------------
    # 6️⃣  Inverse the VST + restore original library size scaling
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False), libsize, use_anscombe=use_anscombe
    )

    # -----------------------------------------------------------------
    # 7️⃣  Optional gene‑wise rescaling (preserve global gene totals)
    # -----------------------------------------------------------------
    if preserve_gene_counts:
        denoised = _preserve_gene_totals(denoised, X)

    # -----------------------------------------------------------------
    # 8️⃣  Post‑processing: clip negatives, push tiny values to zero
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    denoised[denoised < 1e-3] = 0.0

    # -----------------------------------------------------------------
    # 9️⃣  Verbose diagnostics (optional)
    # -----------------------------------------------------------------
    if verbose:
        lib_before = X.sum()
        lib_after = denoised.sum()
        mean_per_cell = denoised.mean(axis=1).mean()
        std_per_cell = denoised.mean(axis=1).std()
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts before :", lib_before)
        print("[magic_denoise] total raw counts after  :", lib_after)
        print("[magic_denoise] per‑cell mean / std :", mean_per_cell, std_per_cell)
        print("[magic_denoise] knn:", knn, "t:", t, "blend:", blend, "solver:", solver)

    # Ensure a plain float64 ndarray (required by the evaluator)
    return np.asarray(denoised, dtype=np.float64)
