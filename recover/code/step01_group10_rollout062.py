# -------------------------------------------------------------
#  Top‑level imports
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings

# -------------------------------------------------------------
#  Helper functions (no closures / lambdas)
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (Anscombe or simple sqrt) to
    raw counts and normalise each cell to sum‑to‑one.

    Returns
    -------
    X_norm : np.ndarray (float32), rows sum to 1
    libsize : np.ndarray (float32), the library size *after* the transform
    """
    X = scprep.utils.toarray(X).astype(np.float32)

    if use_anscombe:
        # 2 * sqrt(x + 3/8) – true variance stabiliser for Poisson
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0).astype(np.float32)
    else:
        X_trans = np.sqrt(X).astype(np.float32)

    # normalise rows to 1 and keep the original (post‑transform) library size
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1, return_library_size=True
    )
    return X_norm, libsize.astype(np.float32)


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Inverse the variance‑stabilising transform and restore the original
    library‑size scaling (still on a per‑cell basis).

    Parameters
    ----------
    X_normed : np.ndarray, shape (n_cells, n_features)
        Denoised data that is still in the transformed (sqrt/Anscombe) space
        and row‑normalised to sum = 1.
    libsize : np.ndarray, shape (n_cells,)
        Library sizes that were returned by ``_variance_stabilise_counts``.
    use_anscombe : bool
        Whether the Anscombe transform was used originally.

    Returns
    -------
    denoised : np.ndarray, shape (n_cells, n_genes)
    """
    if use_anscombe:
        # (x/2)^2 - 3/8  – approximate inverse of the Anscombe transform
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)          # (sqrt(x)/libsize)^2 = x / libsize^2

    # restore per‑cell scaling (the constant libsize multiplies the whole row)
    denoised = X_inv * libsize[:, np.newaxis]
    return np.clip(denoised, 0.0, None)


def _build_diffusion_graph(
    X_norm,
    knn=40,
    n_pca=100,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
):
    """
    Construct a ``graphtools.Graph`` from a row‑normalised matrix.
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
    Return the matrix on which diffusion will be performed.
    * ``approximate`` – low‑dim “NU” representation (fast, memory cheap).
    * ``exact``       – full‑gene representation (slower, exact).
    """
    if solver == "approximate":
        return graph.data_nu          # shape (n_cells, n_components)
    else:
        return scprep.utils.to_array_or_spmatrix(graph.data)  # (n_cells, n_genes)


def _diffuse_representation(diff_op, rep, t):
    """
    Simple repeated multiplication (the legacy MAGIC diffusion step).
    """
    if t <= 0:
        return rep.copy()
    out = rep.copy()
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _blend_original_and_diffused(original, diffused, blend):
    """
    Convex blend   blended = blend·diffused + (1‑blend)·original
    """
    if blend >= 1.0:
        return diffused
    if blend <= 0.0:
        return original
    return blend * diffused + (1.0 - blend) * original


def _teleport_diffusion(diff_op, rep, alpha=0.6, n_iter=6):
    """
    “Teleport” diffusion – the fixed‑point iteration
        Y ← (1‑α)·X + α·T·Y
    converges to (1‑α)∑_{k≥0}α^{k}T^{k}X.
    This gives a smooth weighted average of many diffusion steps while
    staying fast (a handful of matrix‑vector products).
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    X = rep.astype(np.float32, copy=False)
    Y = X.copy()
    for _ in range(n_iter):
        Y = (1.0 - alpha) * X + alpha * diff_op.dot(Y)
    return Y


def _inverse_transform_back_to_gene_space(graph, low_dim, solver="approximate"):
    """
    Map the low‑dim representation back to the original gene space.
    For ``approximate`` we call the provided inverse_transform (a linear map
    learnt by graphtools).  For ``exact`` the low‑dim matrix *already* lives
    in gene space, so we simply return it unchanged.
    """
    if solver == "approximate":
        return graph.inverse_transform(low_dim, columns=None)
    else:
        return low_dim


# -------------------------------------------------------------
#  Main denoising function (signature required by the rubric)
# -------------------------------------------------------------
def magic_denoise(X, **kwargs):
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based pipeline that
    (i) uses the Anscombe VST, (ii) builds a richer neighbour graph,
    (iii) applies a “teleport” diffusion (geometric weighting of many
    diffusion steps) and (iv) optionally runs the exact diffusion on the
    full gene matrix.

    The function follows the required signature ``magic_denoise(X, **kwargs)``.
    Unrecognised keyword arguments are ignored, so the caller can pass any
    subset of the parameters listed below.

    Parameters (available via ``kwargs``)
    -------------------------------------------------
    knn               : int   (default 40)      – number of neighbours.
    n_pca             : int   (default 100)     – PCA dim for graph construction.
    decay             : float (default 1.0)    – kernel decay for graphtools.
    knn_max           : int or None (default None) – upper bound for neighbour search.
    random_state      : int or np.random.RandomState (default None)
    n_jobs            : int   (default 2)      – CPU threads for neighbour search.
    use_anscombe      : bool  (default True)   – apply the Anscombe VST.
    solver            : {"approximate","exact"} (default "approximate")
    alpha             : float (default 0.6)   – teleport weight (0 < α < 1).
    n_iter            : int   (default 6)      – number of teleport iterations.
    blend             : float or None (default None) – legacy convex blend.
    t                 : int   (default 2)      – number of diffusion steps for legacy blend.
    verbose           : bool  (default False) – print a few diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes), dtype float64
        Denoised matrix on the original count scale (the evaluator will
        normalise it internally).
    """
    # -----------------------------------------------------------------
    # 1️⃣  Extract hyper‑parameters (with sensible defaults)
    # -----------------------------------------------------------------
    knn = kwargs.get("knn", 40)
    n_pca = kwargs.get("n_pca", 100)
    decay = kwargs.get("decay", 1.0)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 2)

    use_anscombe = kwargs.get("use_anscombe", True)
    solver = kwargs.get("solver", "approximate")
    alpha = kwargs.get("alpha", 0.6)
    n_iter = kwargs.get("n_iter", 6)

    # legacy arguments (kept for backward compatibility)
    blend = kwargs.get("blend", None)
    t = kwargs.get("t", 2)      # only used when blend is not None
    verbose = kwargs.get("verbose", False)

    # -----------------------------------------------------------------
    # 2️⃣  Variance stabilisation + row‑normalisation
    # -----------------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(X, use_anscombe=use_anscombe)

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
    # 4️⃣  Choose representation to diffuse
    # -----------------------------------------------------------------
    rep = _get_low_dim_representation(graph, solver=solver)

    # -----------------------------------------------------------------
    # 5️⃣  Diffuse
    # -----------------------------------------------------------------
    if blend is not None:
        # ------------------------------- legacy path -------------------------------
        low_diffused = _diffuse_representation(graph.diff_op, rep, t)
        low_blended = _blend_original_and_diffused(rep, low_diffused, blend)
        low_final = low_blended
    else:
        # ---------------------------- modern “teleport” path --------------------
        low_final = _teleport_diffusion(
            graph.diff_op, rep, alpha=alpha, n_iter=n_iter
        )

    # -----------------------------------------------------------------
    # 6️⃣  Map back to gene space (if we worked in low‑dim)
    # -----------------------------------------------------------------
    high_imputed = _inverse_transform_back_to_gene_space(
        graph, low_final, solver=solver
    )

    # -----------------------------------------------------------------
    # 7️⃣  Undo the variance‑stabilising transform and restore library size
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        high_imputed, libsize, use_anscombe=use_anscombe
    )

    # -----------------------------------------------------------------
    # 8️⃣  Optional diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_before = np.asarray(scprep.utils.toarray(X)).sum()
        total_after = denoised.sum()
        print("[magic_denoise] total raw counts before :", total_before)
        print("[magic_denoise] total raw counts after  :", total_after)
        print(
            "[magic_denoise] per‑cell mean (post‑denoise) {:.2f} ± {:.2f}".format(
                denoised.mean(axis=1).mean(),
                denoised.mean(axis=1).std(),
            )
        )

    # Return a plain dense NumPy array (float64) as required by the evaluator
    return np.asarray(denoised, dtype=np.float64)
