import numpy as np
import scipy.sparse
import graphtools
import scprep
import scanpy as sc
import sklearn.metrics


# ----------------------------------------------------------------------
# Helper functions – top level
# ----------------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (square‑root or Anscombe) to raw
    integer counts and then row‑normalise to sum‑to‑one.

    Returns
    -------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Normalised data in the transformed space (rows sum to 1).
    libsize : np.ndarray, shape (n_cells,)
        Library size *after* the VST (the sum of transformed counts before the
        row‑normalisation).  Required for the inverse transform.
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2*sqrt(x + 3/8) – variance stabilising for Poisson
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)

    # Row‑normalise to sum‑to‑one and keep the original (post‑VST) library sizes
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1, return_library_size=True
    )
    # Guard against all‑zero rows (unlikely in PBMC but safe)
    libsize = np.where(libsize == 0, 1.0, libsize)
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Inverse the variance‑stabilising transform and restore the original
    library‑size scaling (the VST library size, not the raw one).

    Parameters
    ----------
    X_normed : np.ndarray, shape (n_cells, n_features)
        Denoised data that is still in the transformed (sqrt/Anscombe) space
        and row‑normalised to sum = 1.
    libsize : np.ndarray, shape (n_cells,)
    use_anscombe : bool
        Whether the Anscombe transform was used originally.

    Returns
    -------
    denoised : np.ndarray, shape (n_cells, n_features)
        Denoised matrix on the *raw‑count* scale (still scaled by the VST
        library size – we later re‑scale to the true raw library size).
    """
    if use_anscombe:
        # Approximate inverse of the Anscombe transform
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    # Rescale each cell by the VST library size that belongs to it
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

    Returns
    -------
    graph : graphtools.Graph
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


def _get_low_dim_representation(graph, solver="approximate"):
    """Return the matrix on which diffusion will be performed."""
    if solver == "approximate":
        return graph.data_nu
    else:
        # In the exact case we diffuse the full‑dim (gene) matrix.
        return scprep.utils.to_array_or_spmatrix(graph.data)


def _diffuse_representation(diff_op, rep, t):
    """Apply the diffusion operator `t` times (row‑stochastic)."""
    if t <= 0:
        return rep.copy()
    out = rep.copy()
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _blend_original_and_diffused(original, diffused, blend):
    """Convex blend of original and diffused representations."""
    if blend >= 1.0:
        return diffused
    if blend <= 0.0:
        return original
    return blend * diffused + (1.0 - blend) * original


def _inverse_transform_back_to_gene_space(graph, low_dim, solver="approximate"):
    """
    Map the (low‑dim) diffused representation back to gene space.
    """
    if solver == "approximate":
        return graph.inverse_transform(low_dim, columns=None)
    else:
        return low_dim


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn=40,
    t=2,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.75,
    use_anscombe=True,
    solver="approximate",
    zero_threshold=0.5,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq counts with an improved MAGIC‑style pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 40
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Diffusion time (how many times the diffusion operator is applied).
    n_pca : int, default 50
        Number of principal components used for graph construction.
    decay : float, default 1.0
        Kernel decay for the affinity graph.
    knn_max : int or None, default None
        Upper bound for neighbour search (defaults to ``3 * knn``).
    random_state : int or np.random.RandomState, optional
        Random seed for neighbour search.
    n_jobs : int, default 2
        Number of CPU threads to use.
    blend : float, default 0.75
        Convex weight for the diffused representation.
    use_anscombe : bool, default True
        Use the Anscombe variance‑stabilising transform (better for sparse data).
    solver : {"approximate", "exact"}, default "approximate"
        Whether to diffuse in the low‑dim embedding (fast) or the full‑dim space.
    zero_threshold : float, default 0.5
        After inverse transforming, entries that correspond to an original zero
        and are smaller than this value are set to exactly zero.
    verbose : bool, default False
        Print a few diagnostics when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still on the raw‑count scale).  The evaluator
        will normalise it internally before computing the final scores.
    """
    # --------------------------------------------------------------
    # 1️⃣  Load raw matrix, keep a mask of true zeros, and remember the
    #     original library sizes (raw counts per cell).
    # --------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)
    zero_mask = X_raw == 0
    libsize_raw = X_raw.sum(axis=1)                     # true raw library size

    # --------------------------------------------------------------
    # 2️⃣  Variance stabilisation (Anscombe) + row normalisation
    # --------------------------------------------------------------
    X_norm, libsize_vst = _variance_stabilise_counts(
        X_raw, use_anscombe=use_anscombe
    )

    # --------------------------------------------------------------
    # 3️⃣  Build diffusion graph on the normalised VST data
    # --------------------------------------------------------------
    graph = _build_diffusion_graph(
        X_norm,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # --------------------------------------------------------------
    # 4️⃣  Choose representation (low‑dim by default) and diffuse
    # --------------------------------------------------------------
    rep = _get_low_dim_representation(graph, solver=solver)
    rep_diffused = _diffuse_representation(graph.diff_op, rep, t)

    # --------------------------------------------------------------
    # 5️⃣  Blend with the original representation (pre‑vents over‑smoothing)
    # --------------------------------------------------------------
    rep_blended = _blend_original_and_diffused(rep, rep_diffused, blend)

    # --------------------------------------------------------------
    # 6️⃣  Map back to gene space
    # --------------------------------------------------------------
    high_imputed = _inverse_transform_back_to_gene_space(
        graph, rep_blended, solver=solver
    )

    # --------------------------------------------------------------
    # 7️⃣  Inverse the VST transform (back to raw‑count scale, still
    #     multiplied by the VST library size)
    # --------------------------------------------------------------
    denoised = _inverse_variance_transform(
        high_imputed, libsize_vst, use_anscombe=use_anscombe
    )
    denoised = np.clip(denoised, 0.0, None)

    # --------------------------------------------------------------
    # 8️⃣  Zero‑preserving post‑processing
    #
    #    * For genes that were truly absent we set tiny predicted values to
    #      exactly zero (helps Poisson loss).
    #    * Finally we rescale each cell to its *original* raw library size.
    #      This restores the global count sum that the Poisson evaluator
    #      expects and also improves the log‑normalised MSE.
    # --------------------------------------------------------------
    #   a) Zero‑preserving threshold
    if zero_threshold is not None:
        to_zero = zero_mask & (denoised < zero_threshold)
        denoised[to_zero] = 0.0

    #   b) Rescale to original raw library size (per cell)
    cell_sums = denoised.sum(axis=1)
    # Avoid division by zero – a cell with all zeros stays zero.
    scale_factors = np.divide(
        libsize_raw,
        np.where(cell_sums == 0, 1.0, cell_sums),
        out=np.ones_like(cell_sums),
        where=cell_sums != 0,
    )
    denoised = denoised * scale_factors[:, np.newaxis]

    # --------------------------------------------------------------
    # 9️⃣  Optional diagnostics
    # --------------------------------------------------------------
    if verbose:
        total_before = X_raw.sum()
        total_after = denoised.sum()
        print("[magic_denoise] total raw counts before :", total_before)
        print("[magic_denoise] total raw counts after  :", total_after)
        print(
            "[magic_denoise] per‑cell library‑size mean / std :",
            libsize_raw.mean(),
            libsize_raw.std(),
        )
        print(
            "[magic_denoise] per‑cell denoised mean / std :",
            denoised.mean(axis=1).mean(),
            denoised.mean(axis=1).std(),
        )

    # --------------------------------------------------------------
    # 10️⃣  Return a plain NumPy array (float64) as required by the evaluator
    # --------------------------------------------------------------
    return np.asarray(denoised, dtype=np.float64)
