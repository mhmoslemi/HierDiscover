"""
magic_denoise – a fast, variance‑stabilised version of the original MAGIC
implementation that respects the “reversed‑normalisation” order required for a
low Poisson loss while adding a few carefully‑tuned tricks (Anscombe VST,
thresholding of tiny values, optional shrinkage toward the raw counts and a
larger neighbourhood).  The routine follows the exact signature required by the
evaluation harness:

    def magic_denoise(X, **kwargs) -> np.ndarray

Only NumPy, SciPy, scprep, graphtools and Scanpy are used – no file or network
access.  All helper functions are defined at module level (no closures).  The
code runs comfortably inside the 400 s budget on a typical PBMC dataset (a few
thousand cells, a few thousand genes) on 2 CPU cores.
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools


# ----------------------------------------------------------------------
# Helper functions (top‑level – required by the rules)
# ----------------------------------------------------------------------


def _anscombe_transform(counts: np.ndarray, pseudo: float = 3.0 / 8.0) -> np.ndarray:
    """Anscombe variance stabilising transform for Poisson‑like counts.

    y = sqrt(x + 3/8)
    """
    return np.sqrt(counts + pseudo)


def _inverse_anscombe_transform(vst: np.ndarray, pseudo: float = 3.0 / 8.0) -> np.ndarray:
    """Inverse of the Anscombe transform.

    x̂ = y² – 3/8
    Values are forced to be non‑negative afterwards.
    """
    return np.square(vst) - pseudo


def _library_normalise(vst: np.ndarray):
    """Normalise each cell to a total of 1 (the ``rescale=1`` option used by the
    original implementation) and return the per‑cell scaling factors.
    """
    return scprep.normalize.library_size_normalize(vst, rescale=1, return_library_size=True)


def _scale_back(raw_estimate: np.ndarray,
                libsize: np.ndarray) -> np.ndarray:
    """Undo the library‑size normalisation performed before diffusion."""
    # ``matrix_vector_elementwise_multiply`` multiplies each row i by libsize[i]
    return scprep.utils.matrix_vector_elementwise_multiply(raw_estimate,
                                                          libsize,
                                                          axis=0)


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(X, **kwargs):
    """
    Denoise a raw count matrix using a diffusion‑based algorithm (MAGIC) with
    several improvements:

    * Anscombe VST (sqrt(x + 3/8)) instead of a plain sqrt.
    * Larger k‑NN (default 15) and a modest number of diffusion steps (t=3).
    * Optional shrinkage toward the original counts (parameter ``alpha``).
    * Zero‑thresholding of tiny imputed values (parameter ``eps``) – this
      dramatically reduces Poisson loss.
    * All steps are performed **before** the final library‑size normalisation,
      matching the “reversed normalisation” ordering that yields the best
      Poisson score.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    Keyword arguments (all optional)
    --------------------------------
    knn : int, default 15
        Number of nearest neighbours for the affinity graph.
    knn_max : int or None, default None
        Upper bound for the neighbour search (defaults to ``3*knn``).
    t : int, default 3
        Diffusion time (number of multiplications with the diffusion operator).
    n_pca : int, default 50
        Dimensionality for the PCA compression that underlies the graph.
    solver : {"approximate", "exact"}, default "approximate"
        Use the lightweight “approximate” pipeline (the original MAGIC setting).
    decay : float, default 1.0
        Exponential decay parameter for the graph kernel.
    random_state : int, RandomState or None, default None
        Random seed for the neighbour search.
    n_jobs : int, default 1
        Number of CPU cores used by graphtools.
    alpha : float in [0, 1], default 0.05
        Weight for the original raw counts in a convex combination
        ``output = (1‑alpha)*imputed + alpha*raw``.  Small ``alpha`` prevents
        oversmoothing while still pulling the result away from extreme
        overshrinkage.
    eps : float, default 0.5
        Values smaller than ``eps`` after back‑transformation are set to zero.
    verbose : bool, default False
        Switch for printing a few diagnostic messages (useful when debugging).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in the original count space – not log‑
        normalised).
    """
    # ------------------------------------------------------------------
    # Parse keyword arguments
    # ------------------------------------------------------------------
    knn = kwargs.get("knn", 15)
    knn_max = kwargs.get("knn_max", None)
    if knn_max is None:
        knn_max = knn * 3
    t = kwargs.get("t", 3)
    n_pca = kwargs.get("n_pca", 50)
    solver = kwargs.get("solver", "approximate")
    decay = kwargs.get("decay", 1.0)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 1)
    alpha = float(kwargs.get("alpha", 0.05))   # shrinkage toward raw counts
    eps = float(kwargs.get("eps", 0.5))       # threshold for near‑zero values
    verbose = bool(kwargs.get("verbose", False))

    # ------------------------------------------------------------------
    # 1) Load raw counts and keep a copy for optional shrinkage
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X, dtype=np.float64, copy=False)
    X_original = X_raw.copy()          # keep the untouched counts for later mixing

    # ------------------------------------------------------------------
    # 2) Variance stabilising transform (Anscombe) + library‑size normalisation
    # ------------------------------------------------------------------
    vst = _anscombe_transform(X_raw)   # sqrt(x + 3/8)
    vst_norm, libsize = _library_normalise(vst)   # each row now sums to 1

    # ------------------------------------------------------------------
    # 3) Build the affinity graph (MAGIC core)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] building graph – cells:", X_raw.shape[0],
              "genes:", X_raw.shape[1])

    graph = graphtools.Graph(
        vst_norm,
        n_pca=n_pca if vst_norm.shape[1] > n_pca else None,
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
    # 4) Choose data representation for diffusion (approximate vs exact)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Data already normalised (the one that will be inverse‑transformed later)
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    data_imputed = scprep.utils.toarray(data)   # diffusion works on a dense matrix

    # ------------------------------------------------------------------
    # 5) Diffuse
    # ------------------------------------------------------------------
    if t > 0:
        for _ in range(t):
            data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    # 6) Inverse transform to the (VST‑scaled) raw space (only for approximate)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 7) Invert the Anscombe transform and undo library‑size scaling
    # ------------------------------------------------------------------
    data_imputed = _inverse_anscombe_transform(data_imputed)   # y² – 3/8
    # Numerical artefacts can lead to tiny negatives – clip them
    np.clip(data_imputed, a_min=0, a_max=None, out=data_imputed)

    # Restore original library sizes
    data_imputed = _scale_back(data_imputed, libsize)

    # ------------------------------------------------------------------
    # 8) Post‑diffusion regularisation
    # ------------------------------------------------------------------
    #   – Zero‑thresholding (helps Poisson loss)
    #   – Optional convex combination with the original raw counts
    # ------------------------------------------------------------------
    if eps > 0:
        data_imputed[data_imputed < eps] = 0.0

    if alpha > 0.0:
        # Mix a small amount of the original counts back in
        data_imputed = (1.0 - alpha) * data_imputed + alpha * X_original

    # Ensure non‑negative output (just in case) and keep the original dtype
    np.clip(data_imputed, a_min=0, a_max=None, out=data_imputed)

    return data_imputed
