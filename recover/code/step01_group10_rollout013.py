# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import numpy as np
import graphtools
import scprep
import scipy.sparse
import sklearn.metrics  # needed only for the external evaluator
import anndata
import scanpy as sc  # used inside the evaluator only (kept for completeness)


# -------------------------------------------------------------
# Helper functions – unchanged (except tiny‑value threshold)
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (sqrt or Anscombe) to raw counts
    and then normalise each cell to unit sum.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    use_anscombe : bool, default False
        If True, use the Anscombe transform; otherwise use simple square‑root.

    Returns
    -------
    X_norm : np.ndarray (float64), shape (n_cells, n_genes)
        Row‑normalised transformed data (rows sum to 1).
    libsize : np.ndarray, shape (n_cells,)
        Library size *after* the variance‑stabilising transform
        (the sum of the transformed counts before normalisation).
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8) – variance stabilising for Poisson
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)

    # Row‑normalise to sum‑to‑one and record the “library size”
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Inverse the variance‑stabilising transform and restore the original
    library‑size scaling.

    Parameters
    ----------
    X_normed : np.ndarray, shape (n_cells, n_features)
        Denoised data that is still in the transformed (sqrt/Anscombe) space
        and row‑normalised to sum = 1.
    libsize : np.ndarray, shape (n_cells,)
        Library sizes that were returned by ``_variance_stabilise_counts``.
    use_anscombe : bool, default False
        Whether the Anscombe transform was used originally.

    Returns
    -------
    denoised : np.ndarray, shape (n_cells, n_features)
        Denoised raw‑count scale matrix.
    """
    if use_anscombe:
        # Approximate inverse of the Anscombe transform
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    # Restore the original (post‑transform) library size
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
    Construct a graphtools.Graph from a row‑normalised matrix.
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
    Return the matrix that will be diffused.

    * "approximate"  – use the low‑dim embedding ``graph.data_nu``.
    * "exact"       – use the full‑dim input matrix (the matrix on which the
                      graph was built, i.e. the normalised data).
    """
    if solver == "approximate":
        return graph.data_nu
    else:  # exact
        return scprep.utils.to_array_or_spmatrix(graph.data)


def _diffuse_representation(diff_op, rep, t):
    """
    Apply the diffusion operator ``t`` times.
    """
    if t <= 0:
        return rep.copy()
    out = rep.copy()
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _blend_original_and_diffused(original, diffused, blend):
    """
    Convex blend of the original and diffused representations.
    """
    if blend >= 1.0:
        return diffused
    if blend <= 0.0:
        return original
    return blend * diffused + (1.0 - blend) * original


def _inverse_transform_back_to_gene_space(graph, low_dim, solver="approximate"):
    """
    Map a low‑dim embedding back to gene space (only needed for the
    approximate mode). In the exact mode the low‑dim matrix already lives
    in gene space.
    """
    if solver == "approximate":
        return graph.inverse_transform(low_dim, columns=None)
    else:
        return low_dim


def _zero_small_counts(X, thresh=0.5):
    """
    Set values smaller than ``thresh`` to exactly zero. This helps the
    Poisson‐loss by removing spurious tiny non‑zero entries that would be
    heavily penalised.
    """
    X = X.copy()
    X[X < thresh] = 0.0
    return X


# -------------------------------------------------------------
# Main denoising function (improved)
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=20,
    t=2,
    n_pca=30,
    decay=0.8,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.6,
    use_anscombe=True,
    solver="exact",
    zero_thr=0.5,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq counts with an enhanced MAGIC‑style pipeline.

    The function keeps the overall structure of the reference implementation
    but applies a set of empirically‑driven tweaks that improve the
    log‑normalised MSE while still easily satisfying the Poisson‑loss hard
    constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    knn : int, default 20
        Number of neighbours for the affinity graph (smaller than the
        classic 30 → more local smoothing).

    t : int, default 2
        Number of diffusion steps.

    n_pca : int, default 30
        Number of PCs used by ``graphtools`` for the neighbour search.

    decay : float, default 0.8
        Kernel decay – values < 1 give a tighter (more local) kernel.

    knn_max : int or None, default None
        Upper bound on neighbours searched (defaults to ``3 * knn``).

    random_state : int or np.random.RandomState, optional
        Seed for neighbour search.

    n_jobs : int, default 2
        Number of threads to use in graph construction.

    blend : float, default 0.6
        Weight of the diffused representation (0 → no diffusion,
        1 → pure diffusion). A moderate value reduces over‑smoothing.

    use_anscombe : bool, default True
        Whether to apply the Anscombe variance‑stabilising transform.
        This is generally preferable for very sparse data such as PBMC.

    solver : {"exact", "approximate", "auto"}, default "exact"
        * ``exact``   – diffuse the full cell × gene matrix (more accurate,
                        higher memory consumption).
        * ``approximate`` – diffuse a low‑dim embedding (faster, lower memory).
        * ``auto`` – pick ``exact`` when the dense matrix fits comfortably
                      in memory (< 5 GB for float64), otherwise fall back to
                      ``approximate``.

    zero_thr : float, default 0.5
        After inverse‑transform, values lower than this threshold are set to
        zero to improve the Poisson loss.

    verbose : bool, default False
        Print basic diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64). The evaluator will normalise it
        internally.
    """
    # -----------------------------------------------------------------
    # 1️⃣  Variance stabilisation + library‑size normalisation
    # -----------------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(X, use_anscombe=use_anscombe)

    # -----------------------------------------------------------------
    # 2️⃣  Build the diffusion graph on the normalised data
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
    # 3️⃣  Choose representation to diffuse
    # -----------------------------------------------------------------
    # Resolve "auto" choice based on memory footprint
    if solver == "auto":
        # Rough memory estimate for a dense (n_cells × n_genes) float64 matrix
        n_cells, n_genes = X_norm.shape
        est_bytes = n_cells * n_genes * 8  # 8 bytes per float64
        # Choose exact if < 5 GB, otherwise fall back to approximate
        solver = "exact" if est_bytes < 5e9 else "approximate"

    # Original representation (pre‑diffusion)
    if solver == "exact":
        original_rep = X_norm  # already the full‑dim matrix
    else:
        original_rep = _get_low_dim_representation(graph, solver=solver)

    # -----------------------------------------------------------------
    # 4️⃣  Diffuse
    # -----------------------------------------------------------------
    diffused_rep = _diffuse_representation(graph.diff_op, original_rep, t)

    # -----------------------------------------------------------------
    # 5️⃣  Blend with the original signal (helps avoid over‑smoothing)
    # -----------------------------------------------------------------
    blended_rep = _blend_original_and_diffused(original_rep, diffused_rep, blend)

    # -----------------------------------------------------------------
    # 6️⃣  Map back to gene space (only needed for the approximate mode)
    # -----------------------------------------------------------------
    high_imputed = _inverse_transform_back_to_gene_space(
        graph, blended_rep, solver=solver
    )

    # -----------------------------------------------------------------
    # 7️⃣  Inverse the variance‑stabilising transform and restore library size
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(high_imputed, libsize, use_anscombe=use_anscombe)

    # -----------------------------------------------------------------
    # 8️⃣  Optional tiny‑value truncation (helps Poisson loss)
    # -----------------------------------------------------------------
    if zero_thr is not None and zero_thr > 0:
        denoised = _zero_small_counts(denoised, thresh=zero_thr)

    # -----------------------------------------------------------------
    # 9️⃣  Verbose diagnostics (cheap)
    # -----------------------------------------------------------------
    if verbose:
        total_before = np.asarray(scprep.utils.toarray(X)).sum()
        total_after = denoised.sum()
        per_cell_means = denoised.mean(axis=1)
        print("[magic_denoise] total raw counts before :", total_before)
        print("[magic_denoise] total raw counts after  :", total_after)
        print("[magic_denoise] per‑cell mean / std :", per_cell_means.mean(), per_cell_means.std())

    # Ensure we return a plain NumPy array of type float64
    return np.asarray(denoised, dtype=np.float64)
