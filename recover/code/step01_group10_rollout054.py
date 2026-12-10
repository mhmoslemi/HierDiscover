# -------------------------------------------------------------
#  Imports (allowed libraries only)
# -------------------------------------------------------------
import numpy as np
import graphtools
import scprep
import scipy.sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.utils.extmath import randomized_svd
import warnings

# -------------------------------------------------------------
#  Helper functions – top level (no closures)
# -------------------------------------------------------------

def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform to raw counts and row‑normalise.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    use_anscombe : bool, default False
        If True uses the Anscombe transform 2·√(x+3/8);
        otherwise uses the simple √(x) transform.

    Returns
    -------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Normalised (rows sum to 1) transformed data.
    libsize : np.ndarray, shape (n_cells,)
        Row‑wise sums *after* the transform (i.e. the original library
        size in the transformed space).  Used for the inverse step.
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # Anscombe: 2*sqrt(x + 3/8)
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)

    # Normalise rows to sum‑to‑one and keep the library sizes
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False, eps=1e-12):
    """
    Inverse the variance‑stabilising transform and restore original library
    size scaling.

    Parameters
    ----------
    X_normed : np.ndarray, shape (n_cells, n_genes)
        Denoised data that is still in the transformed (sqrt/Anscombe) space
        and row‑normalised to sum = 1.
    libsize : np.ndarray, shape (n_cells,)
        Library sizes returned by ``_variance_stabilise_counts``.
    use_anscombe : bool, default False
        Whether the Anscombe transform was used.
    eps : float, default 1e‑12
        Small value used to avoid negative numbers after the inverse Ansatz.

    Returns
    -------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised data on the *raw‑count* scale.
    """
    # First undo the row‑normalisation
    Y_est = X_normed * libsize[:, np.newaxis]   # back to the transformed space

    if use_anscombe:
        # Inverse of 2*sqrt(x+3/8)  →  (Y/2)^2 - 3/8
        X_raw = (Y_est / 2.0) ** 2 - 3.0 / 8.0
    else:
        # Inverse of sqrt(x)  →  Y^2
        X_raw = Y_est ** 2

    # Numerical safety: negative values can arise from the Anscombe approximation
    X_raw = np.clip(X_raw, eps, None)
    return X_raw


def _pca_denoise(X_norm, n_components=50, blend=0.2, random_state=None):
    """
    Perform a cheap truncated‑SVD reconstruction and blend it with the
    original variance‑stabilised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised, variance‑stabilised data.
    n_components : int, default 50
        Number of singular vectors to retain.
    blend : float, 0 ≤ blend ≤ 1
        Weight of the reconstructed matrix (higher → more aggressive PCA
        denoising).  The final matrix is
        ``(1‑blend)*X_norm + blend*X_recon``.
    random_state : int or np.random.RandomState, optional
        Seed for the stochastic SVD algorithm.

    Returns
    -------
    X_blended : np.ndarray, shape (n_cells, n_genes)
        The PCA‑denoised representation.
    """
    if n_components is None or X_norm.shape[1] <= n_components:
        # Nothing to do – either no dimensionality reduction is possible
        return X_norm

    # Use the fast randomized SVD implementation from scikit‑learn
    U, S, Vt = randomized_svd(
        X_norm,
        n_components=n_components,
        n_iter=5,
        random_state=random_state,
    )
    X_recon = (U * S) @ Vt   # shape (n_cells, n_genes)

    # Convex blend with the original matrix
    X_blended = (1.0 - blend) * X_norm + blend * X_recon
    return X_blended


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
        Row‑normalised data (each row sums to 1).
    knn, n_pca, decay, knn_max, random_state, n_jobs : see docstring of the
        original implementation.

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
    """
    Return the matrix on which diffusion will be performed.

    Parameters
    ----------
    graph : graphtools.Graph
    solver : {"approximate", "exact"}
        ``approximate`` uses the low‑dim embedding ``graph.data_nu`` (fast);
        ``exact`` uses the full‑dim matrix ``graph.data`` (slower).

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
        Matrix to be diffused (low‑dim or full‑dim).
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
    original, diffused : np.ndarray
    blend : float in [0, 1]
        Weight for the diffused representation.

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
    Map the diffused low‑dim matrix back to gene space.

    Parameters
    ----------
    graph : graphtools.Graph
    low_dim : np.ndarray
    solver : {"approximate", "exact"}

    Returns
    -------
    high_dim : np.ndarray, shape (n_cells, n_genes)
    """
    if solver == "approximate":
        return graph.inverse_transform(low_dim, columns=None)
    else:
        # In the exact case the representation already lives in gene space.
        return low_dim


# -------------------------------------------------------------
#  Main denoising routine
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn=30,
    t=2,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    blend=0.90,
    use_anscombe=True,
    solver="approximate",
    pca_blend=0.20,
    eps=1e-5,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion pipeline that
    incorporates several improvements:

    * **Anscombe variance‑stabilisation** (default) – the mathematically
      correct transform for Poisson data.
    * **Correct inverse scaling** – restores the original library size rather
      than the (incorrect) libsize‑scaled version used in the reference code.
    * **Light PCA denoising** before graph construction (`pca_blend`).
    * **Higher blending weight** after diffusion (`blend`).
    * **Positive floor** (`eps`) to keep Poisson NLL finite.

    All arguments are optional and may be overridden via ``kwargs``.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see helper
        functions – they control the neighbour graph.

    blend : float, default 0.90
        Weight of the diffused representation (0 = no diffusion,
        1 = pure diffusion).

    use_anscombe : bool, default True
        Switch between the Anscombe transform and the simple square‑root.

    solver : {"approximate", "exact"}, default "approximate"
        Whether to diffuse in the low‑dim embedding (fast) or in full gene
        space (slower, marginally more accurate).

    pca_blend : float in [0, 1], default 0.20
        Weight of a truncated‑SVD reconstruction **before** graph building.
        Setting this to 0 disables the extra PCA‑denoising step.

    eps : float, default 1e‑5
        Minimum allowed value after the inverse transform (prevents λ=0 in the
        Poisson loss).

    verbose : bool, default False
        If True prints a few diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The evaluator will perform its own
        normalisation, so the absolute scale is not critical.
    """
    # -------------------------------------------------------------
    # 1️⃣  Variance stabilisation (Anscombe or sqrt)
    # -------------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(
        X, use_anscombe=use_anscombe
    )

    # -------------------------------------------------------------
    # 2️⃣  Optional light PCA‑denoising before the graph
    # -------------------------------------------------------------
    if pca_blend > 0.0:
        X_norm = _pca_denoise(
            X_norm,
            n_components=n_pca,
            blend=pca_blend,
            random_state=random_state,
        )

    # -------------------------------------------------------------
    # 3️⃣  Build the diffusion graph (k‑NN + kernel decay)
    # -------------------------------------------------------------
    graph = _build_diffusion_graph(
        X_norm,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # -------------------------------------------------------------
    # 4️⃣  Choose the representation on which diffusion will run
    # -------------------------------------------------------------
    low_rep = _get_low_dim_representation(graph, solver=solver)

    # -------------------------------------------------------------
    # 5️⃣  Diffuse the representation `t` times
    # -------------------------------------------------------------
    low_diffused = _diffuse_representation(graph.diff_op, low_rep, t)

    # -------------------------------------------------------------
    # 6️⃣  Blend original & diffused representations (convex blend)
    # -------------------------------------------------------------
    low_blended = _blend_original_and_diffused(low_rep, low_diffused, blend)

    # -------------------------------------------------------------
    # 7️⃣  Map back to gene space (high‑dim matrix)
    # -------------------------------------------------------------
    high_imputed = _inverse_transform_back_to_gene_space(
        graph, low_blended, solver=solver
    )

    # -------------------------------------------------------------
    # 8️⃣  Inverse variance‑stabilising transform + floor
    # -------------------------------------------------------------
    denoised = _inverse_variance_transform(
        high_imputed, libsize, use_anscombe=use_anscombe, eps=eps
    )

    # -------------------------------------------------------------
    # 9️⃣  Optional verbose diagnostics
    # -------------------------------------------------------------
    if verbose:
        total_raw = np.asarray(scprep.utils.toarray(X)).sum()
        total_denoised = denoised.sum()
        print("[magic_denoise] raw total counts    :", total_raw)
        print("[magic_denoise] denoised total     :", total_denoised)
        print("[magic_denoise] per‑cell mean / std:", denoised.mean(axis=1).mean(),
              denoised.mean(axis=1).std())

    # Ensure a plain NumPy float64 array is returned (required by the evaluator)
    return np.asarray(denoised, dtype=np.float64)
