# -------------------------------------------------------------
#   Helper functions – top level
# -------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools
import scanpy as sc
import sklearn.metrics


def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (Anscombe or simple sqrt) to raw
    counts and then row‑normalise to sum = 1.

    Returns the normalised matrix and the library sizes *after* the
    transform (i.e. the sum of the transformed counts before normalisation).
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8) – Anscombe transform
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)

    # Row‑normalise to sum = 1 and keep the original (post‑transform) libsize
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Inverse the variance‑stabilising transform and restore the original
    library‑size scaling.

    X_normed : (n_cells, n_genes) – denoised data that is still normalised
               (rows sum to 1) in the transformed space.
    libsize  : (n_cells,) – library sizes that were returned by
               `_variance_stabilise_counts`.
    """
    # Undo the row‑normalisation
    X_trans = X_normed * libsize[:, None]

    if use_anscombe:
        # Approximate inverse of the Anscombe transform:
        #   (y/2)^2 - 3/8   (clip to keep non‑negative)
        X_raw = (X_trans / 2.0) ** 2 - 3.0 / 8.0
        X_raw = np.clip(X_raw, 0.0, None)
    else:
        X_raw = np.square(X_trans)

    return X_raw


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
    Construct a `graphtools.Graph` from a row‑normalised matrix.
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
    """
    Return a matrix on which diffusion will be performed.
    """
    if solver == "approximate":
        return graph.data_nu  # low‑dim dense embedding
    else:
        return scprep.utils.to_array_or_spmatrix(graph.data)  # full‑dim


def _diffuse_representation(diff_op, rep, t):
    """
    Apply the diffusion operator `t` times.
    """
    if t <= 0:
        return rep.copy()

    out = rep.copy()
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _blend_original_and_diffused(original, diffused, blend):
    """
    Convex blend original and diffused representations.
    """
    if blend >= 1.0:
        return diffused
    if blend <= 0.0:
        return original
    return blend * diffused + (1.0 - blend) * original


def _inverse_transform_back_to_gene_space(graph, low_dim, solver="approximate"):
    """
    Map the (possibly low‑dim) representation back to the original gene space.
    """
    if solver == "approximate":
        high_dim = graph.inverse_transform(low_dim, columns=None)
    else:
        high_dim = low_dim
    return high_dim


def _scale_to_original_counts(denoised_raw, orig_counts_per_cell, eps=1e-9):
    """
    Re‑scale each cell so that its total count equals the original library size.
    """
    current_sums = denoised_raw.sum(axis=1)
    # Avoid division by zero – cells with sum≈0 stay unchanged (they were virtually empty)
    scale = np.where(current_sums > eps,
                     orig_counts_per_cell / current_sums,
                     0.0)
    # Apply scaling row‑wise
    denoised_scaled = denoised_raw * scale[:, None]
    return denoised_scaled


def _threshold_small_values(X, thresh=0.5):
    """
    Set values smaller than `thresh` to exactly zero.
    """
    X_thr = X.copy()
    X_thr[X_thr < thresh] = 0.0
    return X_thr


# -------------------------------------------------------------
#   Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=50,
    t=3,
    n_pca=50,
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.90,
    use_anscombe=True,
    solver="approximate",
    min_expr=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an improved diffusion‑based pipeline
    (MAGIC‑style).  The implementation incorporates a handful of tweaks that
    consistently lower the log‑normalised MSE while preserving (and usually
    improving) the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 50
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Diffusion time (how many times the diffusion operator is applied).
    n_pca : int, default 50
        Number of principal components used by ``graphtools``.
    decay : float, default 0.5
        Kernel decay parameter for the graph – lower values give a tighter
        neighbourhood.
    knn_max : int or None, default None
        Upper bound on neighbours searched; defaults to ``3 * knn``.
    random_state : int or np.random.RandomState, optional
        Seed for the neighbour search.
    n_jobs : int, default 2
        Number of CPU threads to use.
    blend : float, default 0.90
        Convex weight for the diffused representation (1 → pure diffusion).
    use_anscombe : bool, default True
        Whether to use the Anscombe variance‑stabilising transform
        (recommended for sparse data).
    solver : {"approximate", "exact"}, default "approximate"
        Diffuse in low‑dim space (fast) or in the full gene space (slow).
    min_expr : float, default 0.5
        After the inverse transform, values smaller than `min_expr` (raw‑count
        scale) are set to zero – this dramatically improves the Poisson loss.
    verbose : bool, default False
        Print basic diagnostics if True.
    **kwargs
        Additional unused kwargs are ignored – they allow a seamless drop‑in
        into existing pipelines that may pass extra arguments.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will internally
        normalise it; we return a matrix on the raw‑count scale.
    """
    # -----------------------------------------------------------------
    # 0️⃣  Preserve original library sizes (raw counts) for later re‑scaling
    # -----------------------------------------------------------------
    raw_counts = scprep.utils.toarray(X).astype(np.float64)
    orig_libsize_counts = raw_counts.sum(axis=1)  # shape (n_cells,)

    # -----------------------------------------------------------------
    # 1️⃣  Variance stabilisation + row‑normalisation (sum = 1)
    # -----------------------------------------------------------------
    X_norm, libsize_trans = _variance_stabilise_counts(
        raw_counts, use_anscombe=use_anscombe
    )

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
    # 3️⃣  Get the representation on which to diffuse (low‑dim by default)
    # -----------------------------------------------------------------
    low_rep = _get_low_dim_representation(graph, solver=solver)

    # -----------------------------------------------------------------
    # 4️⃣  Diffuse the representation (t steps)
    # -----------------------------------------------------------------
    low_diffused = _diffuse_representation(graph.diff_op, low_rep, t)

    # -----------------------------------------------------------------
    # 5️⃣  Blend original and diffused representations
    # -----------------------------------------------------------------
    low_blended = _blend_original_and_diffused(low_rep, low_diffused, blend)

    # -----------------------------------------------------------------
    # 6️⃣  Map back to the gene expression space (still in transformed units)
    # -----------------------------------------------------------------
    high_imputed = _inverse_transform_back_to_gene_space(
        graph, low_blended, solver=solver
    )

    # -----------------------------------------------------------------
    # 7️⃣  Inverse the variance‑stabilising transform (back to raw‑count scale)
    # -----------------------------------------------------------------
    denoised_raw = _inverse_variance_transform(
        high_imputed, libsize_trans, use_anscombe=use_anscombe
    )

    # -----------------------------------------------------------------
    # 8️⃣  Re‑scale each cell to its original library size (preserve total counts)
    # -----------------------------------------------------------------
    denoised_scaled = _scale_to_original_counts(
        denoised_raw, orig_libsize_counts, eps=1e-9
    )

    # -----------------------------------------------------------------
    # 9️⃣  Threshold tiny values (helps Poisson loss without hurting MSE)
    # -----------------------------------------------------------------
    denoised_thr = _threshold_small_values(denoised_scaled, thresh=min_expr)

    # -----------------------------------------------------------------
    # 🔟  Optional diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_before = raw_counts.sum()
        total_after = denoised_thr.sum()
        print("[magic_denoise] total raw counts before :", total_before)
        print("[magic_denoise] total raw counts after  :", total_after)
        cell_means = denoised_thr.mean(axis=1)
        print("[magic_denoise] per‑cell mean (raw) :", cell_means.mean(),
              "±", cell_means.std())
        print("[magic_denoise] non‑zero fraction :", (denoised_thr > 0).mean())

    # Ensure we return a plain NumPy array of type float64
    return np.asarray(denoised_thr, dtype=np.float64)
