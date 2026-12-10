# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools
import warnings

# -------------------------------------------------------------
# Helper functions – top level as required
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
        If True use the Anscombe transform, otherwise use the simple square‑root.

    Returns
    -------
    X_norm : np.ndarray (float64), shape (n_cells, n_genes)
        Transformed data with each row summing to 1.
    libsize : np.ndarray, shape (n_cells,)
        Library size for each cell *after* the variance‑stabilising transform
        (i.e. the sum of the transformed counts before normalisation).
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8) – variance stabilising for Poisson
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)

    # Normalise rows to sum‑to‑one and keep the original (pre‑normalisation) library sizes
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Invert the variance‑stabilising transform and restore original library‑size scaling.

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

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_features)
        Row‑normalised matrix (each row sums to 1).
    knn : int, default 30
        Number of neighbours for the k‑NN graph.
    n_pca : int, default 50
        Number of principal components used for the affinity graph.
    decay : float, default 1.0
        Kernel decay for ``graphtools``.
    knn_max : int or None
        Upper bound on neighbours searched; defaults to ``3 * knn``.
    random_state : int or np.random.RandomState, optional
        Seed for neighbour search.
    n_jobs : int, default 1
        Number of CPU threads.

    Returns
    -------
    graph : graphtools.Graph
        Fitted diffusion graph.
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

    * ``approximate`` – use the low‑dim embedding ``graph.data_nu`` (fast).
    * ``exact``      – use the full‑dim matrix ``graph.data`` (slower).

    Parameters
    ----------
    graph : graphtools.Graph
    solver : {"approximate", "exact"}

    Returns
    -------
    low_dim : np.ndarray (dense)
    """
    if solver == "approximate":
        return graph.data_nu
    else:
        return scprep.utils.to_array_or_spmatrix(graph.data)


def _diffuse_representation(diff_op, rep, t):
    """
    Apply the diffusion operator `t` times.

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    rep : np.ndarray, shape (n_cells, d)
        Matrix to be diffused.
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


def _gene_blend_weights(X, blend_min=0.5, blend_max=0.95):
    """
    Compute a per‑gene blending weight based on the dropout (zero) fraction.

    Genes that are zero in many cells receive a weight close to ``blend_max``,
    whereas ubiquitously expressed genes receive a weight close to ``blend_min``.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw count matrix (sparse or dense).
    blend_min : float, 0 ≤ blend_min ≤ blend_max ≤ 1
        Minimum blending weight (applied to genes with zero‑fraction = 0).
    blend_max : float
        Maximum blending weight (applied to genes with zero‑fraction = 1).

    Returns
    -------
    weights : np.ndarray, shape (1, n_genes)
        Row vector of per‑gene blend coefficients.
    """
    n_cells = X.shape[0]

    # Count non‑zero entries per gene; works for both sparse and dense X
    if scipy.sparse.issparse(X):
        # (X != 0) returns a sparse boolean matrix; sum over axis=0 gives non‑zero counts
        nonzero_counts = np.asarray((X != 0).sum(axis=0)).ravel()
    else:
        nonzero_counts = np.count_nonzero(X, axis=0)

    zero_frac = 1.0 - nonzero_counts / float(n_cells)   # proportion of cells with a zero for each gene
    zero_frac = np.clip(zero_frac, 0.0, 1.0)

    w = blend_min + (blend_max - blend_min) * zero_frac
    # reshape to (1, n_genes) for broadcasting later
    return w[np.newaxis, :]


def _blend_gene_specific(original, diffused, weights):
    """
    Convex blend of original and diffused matrices using a per‑gene weight.

    Parameters
    ----------
    original : np.ndarray, shape (n_cells, n_genes)
        Original (variance‑stabilised, row‑normalised) data.
    diffused : np.ndarray, shape (n_cells, n_genes)
        Diffused version of the data (same space as ``original``).
    weights : np.ndarray, shape (1, n_genes)
        Row vector of blending coefficients (0 ≤ w ≤ 1).

    Returns
    -------
    blended : np.ndarray, shape (n_cells, n_genes)
    """
    return weights * diffused + (1.0 - weights) * original


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------

def magic_denoise(X, **kwargs):
    """
    Denoise raw scRNA‑seq counts using a MAGIC‑style diffusion pipeline with
    gene‑specific blending and optional Anscombe variance stabilisation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    Keyword arguments (all optional)
    --------------------------------
    knn : int, default 30
        Number of neighbours for the affinity graph.
    t : int, default 3
        Diffusion time (how many times the diffusion operator is applied).
    n_pca : int, default 50
        Number of principal components used by ``graphtools``.
    decay : float, default 1.0
        Kernel decay parameter for the graph.
    knn_max : int or None, default None
        Upper bound on neighbours searched; defaults to ``3 * knn``.
    random_state : int or np.random.RandomState, optional
        Seed for neighbour search.
    n_jobs : int, default 2
        Number of CPU threads to use.
    blend_min : float, default 0.5
        Minimum per‑gene blend weight (for genes with no dropout).
    blend_max : float, default 0.95
        Maximum per‑gene blend weight (for genes that are zero everywhere).
    use_anscombe : bool, default False
        Whether to use the Anscombe variance‑stabilising transform.
    solver : {"approximate", "exact"}, default "approximate"
        Compute diffusion in low‑dim space (fast) or in full‑dim space.
    verbose : bool, default False
        If True, print a few diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still on the raw‑count scale; evaluator
        normalises it internally).
    """
    # -----------------------------------------------------------------
    # Parse keyword arguments with sensible defaults
    # -----------------------------------------------------------------
    knn = kwargs.get('knn', 30)
    t = kwargs.get('t', 3)                     # a slightly larger diffusion than the baseline
    n_pca = kwargs.get('n_pca', 50)
    decay = kwargs.get('decay', 1.0)
    knn_max = kwargs.get('knn_max', None)
    random_state = kwargs.get('random_state', None)
    n_jobs = kwargs.get('n_jobs', 2)
    blend_min = kwargs.get('blend_min', 0.5)
    blend_max = kwargs.get('blend_max', 0.95)
    use_anscombe = kwargs.get('use_anscombe', False)
    solver = kwargs.get('solver', 'approximate')
    verbose = kwargs.get('verbose', False)

    if blend_min < 0.0 or blend_max > 1.0 or blend_min > blend_max:
        raise ValueError("blend_min and blend_max must satisfy 0 ≤ blend_min ≤ blend_max ≤ 1")

    # -----------------------------------------------------------------
    # 1️⃣  Variance stabilisation + library‑size normalisation
    # -----------------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(X, use_anscombe=use_anscombe)

    # -----------------------------------------------------------------
    # 2️⃣  Compute gene‑specific blending weights (higher for high‑dropout genes)
    # -----------------------------------------------------------------
    gene_weights = _gene_blend_weights(X, blend_min=blend_min, blend_max=blend_max)

    # -----------------------------------------------------------------
    # 3️⃣  Build the diffusion graph on the normalised (sqrt/Anscombe) data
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
    # 4️⃣  Low‑dim representation on which diffusion will be performed
    # -----------------------------------------------------------------
    low_rep = _get_low_dim_representation(graph, solver=solver)

    # -----------------------------------------------------------------
    # 5️⃣  Diffuse
    # -----------------------------------------------------------------
    low_diffused = _diffuse_representation(graph.diff_op, low_rep, t)

    # -----------------------------------------------------------------
    # 6️⃣  Map diffused representation back to gene space (approximate case)
    # -----------------------------------------------------------------
    if solver == "approximate":
        high_diffused = graph.inverse_transform(low_diffused, columns=None)
    else:
        # ``low_diffused`` already lives in gene space when solver=="exact"
        high_diffused = low_diffused

    # -----------------------------------------------------------------
    # 7️⃣  Gene‑specific blending of the original (row‑normalised) and
    #     diffused matrices.
    # -----------------------------------------------------------------
    high_original = X_norm                     # row‑normalised, variance‑stabilised matrix
    high_blended = _blend_gene_specific(high_original, high_diffused, gene_weights)

    # -----------------------------------------------------------------
    # 8️⃣  Inverse variance‑stabilising transform and restore library sizes
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(high_blended, libsize, use_anscombe=use_anscombe)

    # -----------------------------------------------------------------
    # 9️⃣  Basic post‑processing: clip negatives (should hardly ever appear)
    # -----------------------------------------------------------------
    denoised = np.clip(denoised, 0.0, None)

    # -----------------------------------------------------------------
    # 🔍 Verbose diagnostics (optional, cheap)
    # -----------------------------------------------------------------
    if verbose:
        total_raw = np.asarray(scprep.utils.toarray(X)).sum()
        total_den = denoised.sum()
        print("[magic_denoise] total raw counts   :", total_raw)
        print("[magic_denoise] total denoised    :", total_den)
        print("[magic_denoise] mean / std per cell (raw):",
              denoised.mean(axis=1).mean(),
              denoised.mean(axis=1).std())
        # Rough estimate of how much diffusion was applied
        diff_norm = np.linalg.norm(high_diffused - high_original) / np.linalg.norm(high_original)
        print("[magic_denoise] relative diffusion magnitude:", diff_norm)

    # -------------------------------------------------------------
    # Return a plain NumPy array (float64) as required by the evaluator
    # -------------------------------------------------------------
    return np.asarray(denoised, dtype=np.float64)
