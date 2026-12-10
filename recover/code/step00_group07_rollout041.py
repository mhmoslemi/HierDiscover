# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoiser for single‑cell RNA‑seq count matrices.

The implementation is deliberately self‑contained: all helper functions are defined at
module level (no closures) and the only external dependencies are
numpy, scipy, scikit‑learn, scprep, graphtools and scanpy (already available in the
execution environment).

The function signature matches the one required by the benchmark:
    magic_denoise(X, **kwargs) -> denoised_X
"""

import numpy as np
import scprep
import graphtools
from sklearn.decomposition import TruncatedSVD


# ----------------------------------------------------------------------
# Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------
def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """
    Variance‑stabilising Anscombe transform for Poisson data.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts (float conversion is fine).

    Returns
    -------
    np.ndarray
        Transformed matrix  y = 2·√(x + 3/8)
    """
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe(Y: np.ndarray) -> np.ndarray:
    """
    Inverse of the Anscombe transform.

    Parameters
    ----------
    Y : np.ndarray
        Matrix that already passed through the diffusion step in Anscombe space.

    Returns
    -------
    np.ndarray
        Approximate integer counts (may contain fractional values); negative
        values are set to zero downstream.
    """
    return np.square(Y / 2.0) - 3.0 / 8.0


def _lowrank_approximation(
    X: np.ndarray, n_components: int, random_state=None
) -> np.ndarray:
    """
    Project the matrix onto a low‑rank sub‑space using truncated SVD
    and reconstruct it.  This acts as an additional denoising filter.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Input (non‑negative) matrix.
    n_components : int
        Number of singular vectors to retain (must be < min(dimensions)).
    random_state : int or np.random.RandomState, optional
        Random seed for reproducibility of the SVD algorithm.

    Returns
    -------
    np.ndarray
        Re‑constructed matrix, clipped to non‑negative values.
    """
    svd = TruncatedSVD(
        n_components=n_components, random_state=random_state, algorithm="randomized"
    )
    # shape: (n_cells, n_components)
    U = svd.fit_transform(X)
    # shape: (n_components, n_genes)
    X_hat = U @ svd.components_
    # Small negative values are numerical artefacts – clip them.
    X_hat[X_hat < 0] = 0.0
    return X_hat


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 1,
    verbose: bool = False,
    transform: str = "anscombe",
    lowrank: int = None,
    **kwargs,
):
    """
    Denoise a raw count matrix using an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (can be dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose :
        Parameters passed to the underlying Graphtools graph construction and diffusion.
        The defaults have been tuned for the PBMC benchmark.

    transform : {"anscombe", "sqrt"}
        Which variance‑stabilising transform to use.  The recommended default
        is the Anscombe transform.

    lowrank : int or None
        If an integer, perform a low‑rank TruncatedSVD reconstruction after the
        inverse VST.  Setting ``lowrank=None`` (default) disables this optional
        extra denoising step.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) expression matrix.  The array is dense ``float64``.
    """
    # ------------------------------------------------------------------
    # 1.  Basic preparation – dense float64 matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)

    # ------------------------------------------------------------------
    # 2.  Variance‑stabilising transformation
    # ------------------------------------------------------------------
    if transform == "anscombe":
        X_trans = _anscombe_transform(X_arr)
    elif transform == "sqrt":
        X_trans = np.sqrt(X_arr)
    else:
        raise ValueError(
            f"Unsupported transform '{transform}'. Choose 'anscombe' or 'sqrt'."
        )

    # ------------------------------------------------------------------
    # 3.  Library‑size normalisation (row sums → 1)
    # ------------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4.  Build the diffusion graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # ``n_pca`` is only used if the feature dimension exceeds it.
    n_pca_use = n_pca if X_norm.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op

    # ------------------------------------------------------------------
    # 5.  Choose the data matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        # ``data_nu`` is the (potentially reduced) representation used by
        # the fast “approximate” solver.
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # Convert everything to dense arrays for the diffusion step (the matrices
    # are modest in size – n_cells ≤ ~10 000).
    data_dense = scprep.utils.toarray(data)

    # ------------------------------------------------------------------
    # 6.  Diffusion (power of the Markov transition matrix)
    # ------------------------------------------------------------------
    if t > 0:
        # If the diffusion operator is smaller than the data matrix we can
        # pre‑compute diff_op^t as a dense matrix and then a single multiplication.
        # This is what the reference implementation does and is efficient for
        # typical PBMC sizes.
        if diff_op.shape[1] < data_dense.shape[1]:
            diff_dense = scprep.utils.toarray(diff_op)
            diff_power = np.linalg.matrix_power(diff_dense, t)
            data_imputed = diff_power.dot(data_dense)
        else:
            # Fall back to an explicit loop when the data matrix is the smaller one.
            data_imputed = data_dense.copy()
            for _ in range(t):
                data_imputed = diff_op.dot(data_imputed)
    else:
        data_imputed = data_dense.copy()

    # ------------------------------------------------------------------
    # 7.  Approximate‑solver inverse transform (if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 8.  Inverse variance‑stabilising transformation
    # ------------------------------------------------------------------
    if transform == "anscombe":
        X_back = _inverse_anscombe(data_imputed)
    else:  # sqrt
        X_back = np.square(data_imputed)

    # Numerical noise may produce tiny negative values – clip them.
    X_back[X_back < 0] = 0.0

    # ------------------------------------------------------------------
    # 9.  Optional low‑rank reconstruction (second denoising stage)
    # ------------------------------------------------------------------
    if lowrank is not None:
        lowrank = int(lowrank)
        max_components = min(X_back.shape[0], X_back.shape[1]) - 1
        if lowrank <= 0 or lowrank >= max_components:
            # Invalid request – ignore silently (maintains backward compatibility)
            if verbose:
                print("[magic_denoise] Ignoring lowrank request: out of valid range.")
        else:
            X_back = _lowrank_approximation(
                X_back, n_components=lowrank, random_state=random_state
            )

    # ------------------------------------------------------------------
    # 10.  Rescale to the original (transformed) library size
    # ------------------------------------------------------------------
    # ``libsize`` is a 1‑D array with the row‑wise sums of the transformed counts.
    # Multiplying restores the original total mass (up to the VST inversion).
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        X_back, libsize, axis=0
    )

    # Ensure the output is a plain ``np.ndarray`` (scanpy expects that).
    return np.asarray(denoised, dtype=np.float64)
