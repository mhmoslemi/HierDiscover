import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import sklearn.metrics   # only needed for the docstring – not used directly


# ----------------------------------------------------------------------
# Helper functions (all top‑level – no closures)
# ----------------------------------------------------------------------
def _select_highly_variable_genes(X: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Return the column indices of the `n_hvg` most variable genes.
    Uses the simple variance‐over‑mean (dispersion) statistic on the
    already transformed matrix `X`.
    """
    n_genes = X.shape[1]
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes)

    # variance gives a good proxy for “highly variable” after the
    # variance‑stabilising transform (log1p or sqrt)
    gene_var = X.var(axis=0)
    # argsort descending variance
    return np.argsort(gene_var)[::-1][:n_hvg]


def _log_transform(X: np.ndarray) -> np.ndarray:
    """log1p transform – works on raw integer counts."""
    return np.log1p(X.astype(np.float64))


def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Square‑root transform – the classic variance stabiliser for Poisson data."""
    return np.sqrt(X.astype(np.float64))


def _apply_diffusion(diff_op: sp.spmatrix, X: np.ndarray, n_steps: int) -> np.ndarray:
    """
    Multiply the diffusion operator `diff_op` with `X` `n_steps` times.
    `diff_op` is a row‑stochastic matrix (usually sparse).
    """
    if n_steps <= 0:
        return X
    out = X
    for _ in range(n_steps):
        out = diff_op.dot(out)
    return out


def _mix_original_and_imputed(
    original: np.ndarray, imputed: np.ndarray, alpha: float
) -> np.ndarray:
    """
    Linear interpolation between the original (pre‑diffusion) matrix and the
    diffused matrix. ``alpha`` is the weight given to the diffused version,
    ``1‑alpha`` to the raw data.
    """
    return (1.0 - alpha) * original + alpha * imputed


def _restore_library_size(
    X: np.ndarray, target_libsize: np.ndarray
) -> np.ndarray:
    """
    Scale each cell so that its total equals the original library size.
    Very small sums are protected against division by zero.
    """
    cur_sum = X.sum(axis=1)
    # avoid division by zero – cells with sum zero stay zero after scaling
    scale = np.divide(
        target_libsize, cur_sum, out=np.zeros_like(target_libsize), where=cur_sum != 0
    )
    return X * scale[:, None]


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 30,
    n_hvg: int = 2000,
    alpha: float = 0.5,
    transform: str = "log1p",
    decay: float = 1,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 1,
    verbose: bool = False,
):
    """
    Denoise a raw count matrix using a diffusion‑based approach that
    follows the “reversed‑normalisation” recipe which works best for the
    Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, default 15
        Number of nearest neighbours for the graph.
    t : int, default 2
        Number of diffusion steps (graph multiplication).  ``t=0`` disables
        diffusion entirely.
    n_pca : int, default 30
        Dimensionality of the PCA space used internally by graphtools.
    n_hvg : int, default 2000
        Number of highly‑variable genes used to construct the neighbourhood
        graph.  If the matrix has fewer genes the full set is used.
    alpha : float, default 0.5
        Weight of the diffused matrix when it is mixed with the original
        (``0`` → no smoothing, ``1`` → only diffused values).
    transform : {"log1p", "sqrt"}, default "log1p"
        Variance‑stabilising transform applied **before** graph construction.
        The inverse transform is applied after diffusion.
    decay : float, default 1
        Kernel decay used by graphtools (identical to the original MAGIC code).
    knn_max : int or None
        Upper bound on the number of neighbours (defaults to ``3*knn``).
    random_state : int, RandomState or None
        Random seed for the graph construction.
    n_jobs : int, default 1
        Number of parallel threads used by graphtools.
    verbose : bool, default False
        Print a few diagnostics (useful for debugging).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix – still on the original count scale.
    """
    # --------------------------------------------------------------
    # 1)  Input conversion & bookkeeping
    # --------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)          # dense, float64
    libsize = X.sum(axis=1)                                 # original library sizes

    if verbose:
        print("[magic_denoise] input shape :", X.shape)
        print("[magic_denoise] mean library size :", libsize.mean())

    # --------------------------------------------------------------
    # 2)  Variance‑stabilising transform (log1p or sqrt)
    # --------------------------------------------------------------
    if transform == "log1p":
        X_t = _log_transform(X)
    elif transform == "sqrt":
        X_t = _sqrt_transform(X)
    else:
        raise ValueError("`transform` must be either 'log1p' or 'sqrt'")

    # --------------------------------------------------------------
    # 3)  Choose highly‑variable genes for the neighbourhood graph
    # --------------------------------------------------------------
    hvgs = _select_highly_variable_genes(X_t, n_hvg)
    X_graph = X_t[:, hvgs]

    if verbose:
        print("[magic_denoise] using {} HVGs (out of {} genes)".format(len(hvgs), X.shape[1]))

    # --------------------------------------------------------------
    # 4)  Build the k‑NN graph (graphtools)
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # sparse, row‑stochastic

    if verbose:
        nnz = diff_op.nnz if sp.issparse(diff_op) else diff_op.size
        print("[magic_denoise] diffusion operator size :", diff_op.shape, "nnz =", nnz)

    # --------------------------------------------------------------
    # 5)  Diffuse the *full* (all‑gene) transformed matrix
    # --------------------------------------------------------------
    # NOTE: we diffuse the already transformed matrix (log or sqrt) – this
    # follows the "denoise first, normalise later" guideline.
    imputed = _apply_diffusion(diff_op, X_t, t)

    # --------------------------------------------------------------
    # 6)  Linear mixing with the original transformed data
    # --------------------------------------------------------------
    X_mixed = _mix_original_and_imputed(X_t, imputed, alpha)

    # --------------------------------------------------------------
    # 7)  Inverse transform back to the count scale
    # --------------------------------------------------------------
    if transform == "log1p":
        denoised = np.expm1(X_mixed)          # back to pseudo‑counts
    else:  # sqrt
        denoised = np.square(X_mixed)

    # Ensure non‑negative values (tiny negatives can appear because of
    # floating‑point noise after the inverse transform).
    denoised = np.clip(denoised, 0.0, None)

    # --------------------------------------------------------------
    # 8)  Restore the original library size (reverse normalisation)
    # --------------------------------------------------------------
    denoised = _restore_library_size(denoised, libsize)

    if verbose:
        print("[magic_denoise] finished – denoised matrix sum :", denoised.sum())
        print("[magic_denoise] per‑cell median library size :", np.median(denoised.sum(axis=1)))

    return denoised
