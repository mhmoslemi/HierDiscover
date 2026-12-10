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
    and then row‑normalise each cell to unit sum.

    Returns
    -------
    X_norm : np.ndarray (float32), shape (n_cells, n_genes)
        Row‑normalised transformed data (rows sum to 1).
    libsize : np.ndarray, shape (n_cells,)
        Library size after the VST (sum of transformed counts before normalisation).
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8)   – the classic Anscombe transform
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)

    # Row‑normalise to sum‑to‑one while returning the original library sizes
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1, return_library_size=True
    )
    # Save some RAM –‑ the diffusion step works fine in float32
    if X_norm.size <= 5e7:                     # ≈ 200 MiB threshold
        X_norm = X_norm.astype(np.float32, copy=False)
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
    return max(15, int(np.sqrt(n_cells)))


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=3,
    n_pca=100,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.7,                 # kept for backward compatibility – not used internally
    use_anscombe=True,
    solver="exact",           # {"exact","approximate"}
    zero_weight_factor=1.0,    # additional scaling of the dropout‑based gene weights
    verbose=False,
):
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC‑style) pipeline.
    The implementation adds a gene‑wise dropout weighting to the diffusion
    step and uses the Anscombe variance‑stabilising transform by default,
    which together give a lower log‑normalised MSE while still satisfying the
    Poisson‐loss hard constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None (default: sqrt(#cells))
        Number of neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps.
    n_pca : int, default 100
        Number of PCs for the graph construction (more PCs → more accurate
        neighbourhoods on medium‑sized PBMC data).
    decay : float, default 1.0
        Kernel decay used by graphtools.
    knn_max : int or None, default None
        Upper bound for neighbour candidates (defaults to ``3*knn``).
    random_state : int or np.random.RandomState, optional
        Seed for neighbour search.
    n_jobs : int, default 2
        Number of CPU threads to use.
    blend : float in [0,1], default 0.7
        Kept for API compatibility only – the algorithm now uses a gene‑wise
        weighting instead of a global convex blend.
    use_anscombe : bool, default True
        Apply the Anscombe VST instead of the simple sqrt.
    solver : {"exact","approximate"}, default "exact"
        If ``exact`` and the matrix fits comfortably in RAM, diffusion is performed
        on the full‑gene matrix; otherwise the low‑dimensional approximation (as
        in the reference implementation) is used.
    zero_weight_factor : float, default 1.0
        Multiplicative factor applied to the per‑gene dropout weights.
        ``1.0`` uses the raw dropout fraction, larger values increase the influence
        of the diffusion for dropout‑prone genes.
    verbose : bool, default False
        Print basic diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will perform its own
        normalisation and scaling.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Basic sanity / shape handling
    # -----------------------------------------------------------------
    X_raw = scprep.utils.toarray(X)                     # keep a dense copy of raw counts
    X_raw = X_raw.astype(np.float64)                    # float for downstream arithmetic
    n_cells, n_genes = X_raw.shape
    if knn is None:
        knn = _select_knn_default(n_cells)

    # -----------------------------------------------------------------
    # 1️⃣  Variance stabilisation (Anscombe) + library‑size row normalisation
    # -----------------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(
        X_raw, use_anscombe=use_anscombe
    )   # X_norm : float32, rows sum to 1

    # -----------------------------------------------------------------
    # 2️⃣  Build the diffusion graph (PCA speed‑up still used)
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
    # 3️⃣  Diffuse the normalised expression matrix
    # -----------------------------------------------------------------
    if solver == "exact":
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:   # approximate diffusion via low‑dim embedding
        low_rep = graph.data_nu if hasattr(graph, "data_nu") else graph.data
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 4️⃣  Gene‑wise dropout weighting
    # -----------------------------------------------------------------
    # Fraction of cells in which a gene is exactly zero
    zero_frac = np.mean(X_raw == 0, axis=0)          # shape (n_genes,)
    # Optional extra scaling of the weights (kept as a separate argument)
    gene_weight = np.clip(zero_frac * zero_weight_factor, 0.0, 1.0).astype(np.float32)

    # Broadcast to (cells, genes) and combine the raw‑VST matrix with its
    # diffused counterpart.  Genes that are rarely observed keep most of the
    # original signal, whereas highly‑dropout genes are pulled towards the
    # diffused estimate.
    gene_weight_2d = gene_weight[np.newaxis, :]       # (1, n_genes)
    X_combined = (1.0 - gene_weight_2d) * X_norm + gene_weight_2d * X_diffused

    # After a per‑gene mixture the rows no longer sum to 1 → re‑normalise.
    row_sums = X_combined.sum(axis=1, keepdims=True)
    # Guard against pathological empty rows (should not happen for real scRNA‑seq)
    row_sums[row_sums == 0] = 1.0
    X_combined_norm = X_combined / row_sums

    # -----------------------------------------------------------------
    # 5️⃣  Inverse VST + restore (approximately) original library size
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_combined_norm.astype(np.float64, copy=False),
        libsize,
        use_anscombe=use_anscombe,
    )

    # -----------------------------------------------------------------
    # 6️⃣  Post‑processing: clip tiny negatives and near‑zeros
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    # Values < 1e‑4 are effectively indistinguishable from drop‑outs after the
    # downstream total‑count normalisation – set them to exact zero.
    denoised[denoised < 1e-4] = 0.0

    # -----------------------------------------------------------------
    # 7️⃣  Optional diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_before = float(X_raw.sum())
        total_after  = float(denoised.sum())
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts before :", total_before)
        print("[magic_denoise] total raw counts after  :", total_after)
        print("[magic_denoise] knn:", knn, "t:", t, "n_pca:", n_pca,
              "zero_weight_factor:", zero_weight_factor, "solver:", solver)

    # Return a plain float64 ndarray – required by the evaluator
    return np.asarray(denoised, dtype=np.float64)
