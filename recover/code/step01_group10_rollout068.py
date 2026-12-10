# -------------------------------------------------------------
# Imports (only the allowed libraries)
# -------------------------------------------------------------
import numpy as np
import graphtools
import scprep
import scprep.utils
import scprep.normalize
import scipy.sparse
import sklearn.metrics


# -------------------------------------------------------------
# Helper functions – they are defined at the top level
# -------------------------------------------------------------
def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform (square‑root or Anscombe) to
    raw counts and then row‑normalise to unit sum.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    use_anscombe : bool, default False
        If True use the Anscombe transform (2·sqrt(x+3/8)), otherwise the
        simple square‑root.

    Returns
    -------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Normalised data (each row sums to 1) in the transformed space.
    libsize : np.ndarray, shape (n_cells,)
        Library size **after** the variance‑stabilising transform
        (i.e. the sum of the transformed counts before normalisation).
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)          # Anscombe VST
    else:
        X_trans = np.sqrt(X)                           # simple sqrt VST

    # Row‑normalise to sum‑to‑one and keep the (pre‑normalisation) library size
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
        Denoised matrix on the raw‑count scale.
    """
    if use_anscombe:
        # Approximate inverse of the Anscombe transform
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        X_inv = np.square(X_normed)

    # Restore the library size that belongs to each cell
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
    Construct a `graphtools.Graph` from a normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_features)
        Row‑normalised matrix (each row sums to 1).
    knn : int, default 30
        Number of neighbours used for the k‑NN graph.
    n_pca : int, default 50
        Number of principal components on which the affinity graph is built.
        If the feature dimension is smaller than ``n_pca`` the argument is ignored.
    decay : float, default 1.0
        Kernel decay used by ``graphtools``.
    knn_max : int or None
        Upper bound on neighbours searched; defaults to ``3 * knn``.
    random_state : int or np.random.RandomState, optional
        Random seed for the neighbour search.
    n_jobs : int, default 1
        How many threads to use.

    Returns
    -------
    graph : graphtools.Graph
        The fitted diffusion graph.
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

    * ``approximate``  – use the low‑dim representation ``graph.data_nu`` (fast).
    * ``exact``       – use the full‑dim representation ``graph.data`` (slower).

    Parameters
    ----------
    graph : graphtools.Graph
    solver : {"approximate", "exact"}

    Returns
    -------
    low_dim : np.ndarray (dense)
    """
    if solver == "approximate":
        low_dim = graph.data_nu
    else:
        low_dim = scprep.utils.to_array_or_spmatrix(graph.data)
    return low_dim


def _diffuse_representation(diff_op, rep, t):
    """
    Apply the diffusion operator `t` times.

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    rep : np.ndarray, shape (n_cells, d)
        Matrix (low‑dim or full‑dim) to be diffused.
    t : int
        Number of diffusion steps.

    Returns
    -------
    diffused : np.ndarray, shape (n_cells, d)
    """
    if t <= 0:
        return rep.copy()

    out = rep.copy()
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _blend_original_and_diffused(original, diffused, blend):
    """
    Convex blend of the original representation and the diffused one.

    Parameters
    ----------
    original : np.ndarray
    diffused : np.ndarray
    blend : float, 0 ≤ blend ≤ 1
        Weight for the diffused representation. ``blend=1`` → pure diffusion,
        ``blend=0`` → no diffusion.

    Returns
    -------
    blended : np.ndarray
    """
    if blend >= 1.0:
        return diffused
    if blend <= 0.0:
        return original
    return blend * diffused + (1.0 - blend) * original


def _inverse_transform_back_to_gene_space(graph, low_dim, solver="approximate"):
    """
    Map the low‑dim matrix back to the original gene space.

    Parameters
    ----------
    graph : graphtools.Graph
    low_dim : np.ndarray
        Diffused (and possibly blended) low‑dim representation.
    solver : {"approximate", "exact"}

    Returns
    -------
    high_dim : np.ndarray, shape (n_cells, n_genes)
    """
    if solver == "approximate":
        high_dim = graph.inverse_transform(low_dim, columns=None)
    else:
        # In the exact case the representation already lives in gene space.
        high_dim = low_dim
    return high_dim


def _select_variable_genes(X_norm, n_top):
    """
    Simple variance‑based gene selection.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (rows sum to 1).
    n_top : int
        Number of genes to keep (most variable).

    Returns
    -------
    var_idx : np.ndarray, shape (n_top,)
        Indices of the selected genes (unsorted, but deterministic).
    """
    if n_top >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Compute per‑gene variance (across cells)
    gene_var = np.var(X_norm, axis=0)

    # argpartition is O(n) and gives the top‑k values unsorted;
    # we then sort them for reproducibility.
    top_unsorted = np.argpartition(-gene_var, n_top - 1)[:n_top]
    top_sorted = top_unsorted[np.argsort(-gene_var[top_unsorted])]
    return top_sorted


# -------------------------------------------------------------
# Main denoising function (improved)
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=30,
    t=2,
    n_pca=100,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.8,
    variable_genes=2000,
    use_anscombe=True,
    solver="approximate",
    verbose=False,
    **kwargs,
):
    """
    Improved MAGIC‑style denoising for raw scRNA‑seq counts.

    The routine follows the successful “reversed‑normalisation” pipeline
    (variance‑stabilise → normalise → diffusion → inverse transform) while
    adding two modest but effective tweaks:

    1. **Anscombe transform** – more accurate variance‑stabilisation for Poisson data.
    2. **Gene‑selection for graph construction** – only the most variable
       ``variable_genes`` are used to build the affinity graph.  This prevents
       the noisy low‑information genes from perturbing the neighbourhood
       structure while still keeping the original values for all genes.

    The function is fully configurable and returns a dense ``float64`` matrix
    of the same shape as ``X`` (raw‑count scale).  The downstream evaluator
    normalises it again, so the absolute library size is not critical; however
    we keep the original library‑size scaling to stay close to the true
    expression values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 30
        Number of neighbours for the cell‑cell affinity graph.
    t : int, default 2
        Diffusion time (how many times the diffusion operator is applied).
    n_pca : int, default 100
        Number of principal components used by ``graphtools``.
    decay : float, default 1.0
        Kernel decay parameter for the graph.
    knn_max : int or None, default None
        Upper bound on neighbours searched; defaults to ``3 * knn``.
    random_state : int or np.random.RandomState, optional
        Random seed for the neighbour search.
    n_jobs : int, default 2
        Number of CPU threads to use.
    blend : float, default 0.8
        Convex weight for the diffused representation (higher values give
        stronger smoothing).
    variable_genes : int, default 2000
        Number of most‑variable genes that are used to construct the diffusion
        graph.  All genes are retained in the final output.
    use_anscombe : bool, default True
        Switch between simple sqrt VST (False) and the more accurate Anscombe
        VST (True).
    solver : {"approximate", "exact"}, default "approximate"
        ``approximate`` works in a low‑dim embedding (fast, memory‑efficient);
        ``exact`` diffuses the full matrix (slower, slightly more faithful).
    verbose : bool, default False
        If True, prints a few diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (raw‑count scale).
    """
    # ---------------------------------------------------------
    # 1️⃣  Variance stabilisation + row‑normalisation
    # ---------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(X, use_anscombe=use_anscombe)

    # ---------------------------------------------------------
    # 2️⃣  Variable‑gene selection for graph construction
    # ---------------------------------------------------------
    n_cells, n_genes = X_norm.shape
    n_keep = min(variable_genes, n_genes)
    var_idx = _select_variable_genes(X_norm, n_keep)

    # The matrix the graph will see – only the selected genes
    X_for_graph = X_norm[:, var_idx]

    # ---------------------------------------------------------
    # 3️⃣  Build the diffusion graph on the selected genes
    # ---------------------------------------------------------
    graph = _build_diffusion_graph(
        X_for_graph,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # ---------------------------------------------------------
    # 4️⃣  Low‑dim representation (approximate is the default fast path)
    # ---------------------------------------------------------
    low_rep = _get_low_dim_representation(graph, solver=solver)

    # ---------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # ---------------------------------------------------------
    low_diffused = _diffuse_representation(graph.diff_op, low_rep, t)

    # ---------------------------------------------------------
    # 6️⃣  Blend original & diffused low‑dim representations
    # ---------------------------------------------------------
    low_blended = _blend_original_and_diffused(low_rep, low_diffused, blend)

    # ---------------------------------------------------------
    # 7️⃣  Map back to gene space – this yields an imputed matrix for
    #     ONLY the selected genes
    # ---------------------------------------------------------
    high_imputed_subset = _inverse_transform_back_to_gene_space(
        graph, low_blended, solver=solver
    )  # shape (n_cells, n_keep)

    # ---------------------------------------------------------
    # 8️⃣  Merge the imputed subset with the untouched remainder
    # ---------------------------------------------------------
    merged_norm = X_norm.copy()
    merged_norm[:, var_idx] = high_imputed_subset

    # Row‑renormalise after the merge (still in the transformed space)
    merged_norm, _ = scprep.normalize.library_size_normalize(
        merged_norm, rescale=1, return_library_size=True
    )

    # ---------------------------------------------------------
    # 9️⃣  Inverse the variance‑stabilising transform → raw‑count scale
    # ---------------------------------------------------------
    denoised = _inverse_variance_transform(
        merged_norm, libsize, use_anscombe=use_anscombe
    )

    # ---------------------------------------------------------
    # 10️⃣  Optional diagnostics
    # ---------------------------------------------------------
    if verbose:
        total_raw_before = np.asarray(scprep.utils.toarray(X)).sum()
        total_raw_after = denoised.sum()
        print("[magic_denoise] total raw counts before :", total_raw_before)
        print("[magic_denoise] total raw counts after  :", total_raw_after)
        print("[magic_denoise] per‑cell mean / std :", denoised.mean(axis=1).mean(),
              denoised.mean(axis=1).std())

    # Ensure a plain NumPy array of the required dtype is returned
    return np.asarray(denoised, dtype=np.float64)
