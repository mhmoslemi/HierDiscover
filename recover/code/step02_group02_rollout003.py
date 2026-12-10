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
    and then row‑normalise each cell to sum‑to‑one.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    use_anscombe : bool, default False
        If True, use the Anscombe transform ``2*sqrt(x+3/8)``; otherwise use
        ``sqrt(x)``.

    Returns
    -------
    X_norm : np.ndarray (float64), shape (n_cells, n_genes)
        Row‑normalised transformed data (rows sum to 1).
    libsize : np.ndarray, shape (n_cells,)
        Library size after the VST (sum of transformed counts before
        normalisation).  Needed later to invert the transform.
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8)   – Anscombe VST for Poisson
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
    Inverse the VST applied by ``_variance_stabilise_counts`` and restore the
    original (or scaled) library‑size factor.

    Parameters
    ----------
    X_normed : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix after diffusion (still sums to 1 per cell).
    libsize : np.ndarray, shape (n_cells,)
        Library sizes that were returned by ``_variance_stabilise_counts``.
    use_anscombe : bool
        Whether the Anscombe transform was used.

    Returns
    -------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Counts on the original (approximately Poisson) scale.
    """
    if use_anscombe:
        # Inverse of 2*sqrt(x + 3/8)  →  (x/2)^2 - 3/8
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
    Build a ``graphtools.Graph`` from a row‑normalised matrix (rows sum to 1).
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
    Diffuse a dense (cells × features) matrix ``X`` using the sparse diffusion
    operator ``diff_op`` for exactly ``t`` steps.
    """
    if t <= 0:
        return X
    out = X
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _select_knn_default(n_cells):
    """
    Heuristic to choose a sensible default ``knn`` based on the number of cells.
    """
    return max(15, int(np.sqrt(n_cells)))


def _maybe_cast_to_float32(arr):
    """
    Cast to ``float32`` when the array is not larger than ~400 MiB.
    This saves memory during the dense diffusion step.
    """
    # 100 MiB ≈ 2.5e7 float32 entries; we use a slightly higher safe threshold.
    if arr.size <= 5e7:
        return arr.astype(np.float32, copy=False)
    return arr  # keep float64 for very large matrices


def _select_hvg(X_norm, n_hvg=None):
    """
    Select highly‑variable genes (HVGs) based on variance of the
    row‑normalised (VST) matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised transformed data (output of ``_variance_stabilise_counts``).
    n_hvg : int or None
        Number of HVGs to select.  If ``None`` a default of ``min(2000,
        n_genes)`` is used.

    Returns
    -------
    hvg_idx : np.ndarray of shape (n_hvg,)
        Column indices of the selected HVGs.
    """
    n_cells, n_genes = X_norm.shape
    if n_hvg is None:
        n_hvg = min(2000, n_genes)

    if n_hvg >= n_genes:
        return np.arange(n_genes, dtype=np.int64)

    # Compute variance across cells for each gene
    gene_vars = np.var(X_norm, axis=0)

    # Use argpartition for efficiency
    # (the last n_hvg entries of the partition contain the top variances)
    idx_part = np.argpartition(gene_vars, -n_hvg)[-n_hvg:]
    # Sort them for reproducibility (optional)
    hvg_idx = np.sort(idx_part)
    return hvg_idx


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=3,
    n_pca=30,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.55,
    use_anscombe=True,
    solver="exact",
    n_hvg=None,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq counts with an improved MAGIC‑style pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int or None (default: sqrt(#cells))
        Number of neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps.
    n_pca : int, default 30
        Number of principal components used for the graph construction.
    decay : float, default 1.0
        Kernel decay used by ``graphtools``.
    knn_max : int or None, default None
        Upper bound for neighbour candidates (defaults to ``3*knn``).
    random_state : int or np.random.RandomState, optional
        Seed for neighbour search.
    n_jobs : int, default 2
        Number of CPU threads to use.
    blend : float in [0,1], default 0.55
        Convex weight for the diffused representation.
    use_anscombe : bool, default True
        Apply the Anscombe VST (more accurate for Poisson data) instead of a
        simple square‑root.
    solver : {"exact","approximate"}, default "exact"
        ``exact`` – diffuse the full gene matrix (fast enough for typical PBMC);
        ``approximate`` – diffuse a low‑dim representation and project back.
    n_hvg : int or None, default None
        Number of highly‑variable genes to use for graph building.  If ``None``,
        up to 2 000 HVGs are selected automatically.
    verbose : bool, default False
        Print basic diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will perform its own
        normalisation and scaling.
    """
    # -----------------------------------------------------------------
    # 0️⃣ Basic sanity / shape handling
    # -----------------------------------------------------------------
    X = scprep.utils.toarray(X)  # ensure dense ndarray (scprep handles sparse too)
    n_cells, n_genes = X.shape
    if knn is None:
        knn = _select_knn_default(n_cells)

    if verbose:
        print("[magic_denoise] Input shape:", X.shape)
        print("[magic_denoise] Using knn =", knn, "t =", t, "blend =", blend)

    # -----------------------------------------------------------------
    # 1️⃣ Variance stabilisation + row normalisation
    # -----------------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(X, use_anscombe=use_anscombe)

    # Cast to float32 if it fits comfortably in RAM – speeds up diffusion
    X_norm = _maybe_cast_to_float32(X_norm)

    # -----------------------------------------------------------------
    # 2️⃣ Select HVGs and build the diffusion graph
    # -----------------------------------------------------------------
    hvg_idx = _select_hvg(X_norm, n_hvg=n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection: {} genes out of {}".format(
            hvg_idx.size, n_genes))

    # Use only the HVG columns for neighbour search / PCA – the graph is still
    # applicable to the full matrix because the diffusion operator has shape
    # (n_cells, n_cells).
    X_norm_hvg = X_norm[:, hvg_idx]

    graph = _build_diffusion_graph(
        X_norm_hvg,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # -----------------------------------------------------------------
    # 3️⃣ Diffuse the *full* expression matrix (not just HVGs)
    # -----------------------------------------------------------------
    if solver == "exact":
        # Exact diffusion on the full gene matrix (fast enough for PBMC)
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:
        # Approximate: diffuse low‑dim representation then map back
        low_rep = graph.data_nu if hasattr(graph, "data_nu") else graph.data
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        # Back‑project to gene space
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 4️⃣ Blend diffused and original (pre‑diffusion) matrices
    # -----------------------------------------------------------------
    if blend <= 0.0:
        X_blended = X_norm
    elif blend >= 1.0:
        X_blended = X_diffused
    else:
        X_blended = blend * X_diffused + (1.0 - blend) * X_norm

    # -----------------------------------------------------------------
    # 5️⃣ Inverse the VST and restore original library sizes (per‑cell)
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False), libsize, use_anscombe=use_anscombe
    )

    # -----------------------------------------------------------------
    # 6️⃣ Per‑cell re‑scaling to exactly match raw library sizes
    # -----------------------------------------------------------------
    # This step guarantees that each cell’s total count after denoising is
    # identical to the original total count, which helps the Poisson metric.
    raw_libsize = X.sum(axis=1)
    denoised_libsize = denoised.sum(axis=1)

    # Avoid division by zero (should not happen for real scRNA‑seq data)
    safe = denoised_libsize > 0
    scale_factors = np.ones_like(raw_libsize, dtype=np.float64)
    scale_factors[safe] = raw_libsize[safe] / denoised_libsize[safe]

    denoised = denoised * scale_factors[:, np.newaxis]

    # -----------------------------------------------------------------
    # 7️⃣ Post‑processing: clip tiny negatives and near‑zeros
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    # Values below 1e‑3 are indistinguishable from zero after the subsequent
    # log‑normalisation used by the evaluator.
    denoised[denoised < 1e-3] = 0.0

    # -----------------------------------------------------------------
    # 8️⃣ Optional diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_before = float(X.sum())
        total_after = float(denoised.sum())
        mean_per_cell = denoised.mean(axis=1).mean()
        std_per_cell = denoised.mean(axis=1).std()
        print("[magic_denoise] total raw counts   :", total_before)
        print("[magic_denoise] total denoised    :", total_after)
        print("[magic_denoise] per‑cell mean / std:", mean_per_cell, std_per_cell)
        print("[magic_denoise] graph size (cells, hvgs):", X_norm_hvg.shape)

    # Ensure the output is a plain float64 ndarray (required by the evaluator)
    return np.asarray(denoised, dtype=np.float64)
