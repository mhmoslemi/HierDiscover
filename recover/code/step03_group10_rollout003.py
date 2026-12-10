# ==============================================================
#  Helper functions (top‑level, no closures / lambdas)
# ==============================================================

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Variance‑stabilising Anscombe transform for Poisson‑distributed counts.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (converted to float).

    Returns
    -------
    np.ndarray
        Transformed values.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform.

    x̂ = (y/2)² – 3/8   (clipped at 0)

    This is the standard unbiased inverse used in the original
    MAGIC implementation. For very small values the result is forced
    to zero later by the optional ``small_threshold`` step.

    Parameters
    ----------
    transformed : np.ndarray
        Values after the Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximate count‑scale values (still floating point).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """
    Apply the diffusion operator `diff_op` a total of `t` times.
    For small cell numbers we compute a dense matrix power,
    otherwise we multiply iteratively (works for sparse `diff_op`).

    Parameters
    ----------
    diff_op : np.ndarray or scipy.sparse.spmatrix
        The single‑step diffusion matrix (shape n_cells × n_cells).
    data : np.ndarray
        Data to be diffused (shape n_cells × n_features).
    t : int
        Number of diffusion steps.
    verbose : bool, default False
        Verbosity flag.

    Returns
    -------
    np.ndarray
        Diffused data (same shape as ``data``).
    """
    if t <= 0:
        return data

    # Dense matrix‑power is cheap for <5 000 cells
    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix_power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        # Sparse or large: iterative multiplication
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


def _scale_to_original_library(imputed_norm: np.ndarray,
                               raw_libsize: np.ndarray,
                               eps: float = 1e-12) -> np.ndarray:
    """
    Rescale each cell of ``imputed_norm`` (which currently sums to ~1)
    to the original raw library size.

    Parameters
    ----------
    imputed_norm : np.ndarray, shape (n_cells, n_genes)
        Matrix after inverse VST, still library‑size normalised.
    raw_libsize : np.ndarray, shape (n_cells,)
        Sum of raw counts for each cell (original library sizes).
    eps : float, optional
        Small constant to avoid division‑by‑zero.

    Returns
    -------
    np.ndarray
        Matrix with the same gene‑wise proportions but with each row
        scaled to the original raw library size.
    """
    row_sum = imputed_norm.sum(axis=1, keepdims=True)
    # Guard against rows that are all zero after diffusion
    row_sum[row_sum == 0] = eps
    scaling = raw_libsize[:, None] / row_sum
    return imputed_norm * scaling


# ==============================================================
#  Main denoising routine
# ==============================================================

def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 100,
    n_hvgs: int | None = 2000,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: float | None = 0.2,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an improved MAGIC‑style pipeline.

    The algorithm follows the “reversed‑normalisation” trick that
    gives excellent Poisson‑loss behaviour:

    1.  Anscombe variance‑stabilising transform (VST).
    2.  Library‑size normalisation **after** VST.
    3.  Build a k‑NN graph on highly‑variable genes.
    4.  Diffuse the *full* normalised matrix (no low‑rank shortcut).
    5.  Inverse VST.
    6.  Rescale each cell back to its **original raw library size**.
    7.  (Optional) blend a tiny fraction of the raw counts.
    8.  (Optional) hard‑threshold very small values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 30
        Number of neighbours for the cell graph.
    t : int, default 3
        Number of diffusion steps.
    n_pca : int, default 100
        Number of PCA components used internally by ``graphtools.Graph``.
    n_hvgs : int or None, default 2000
        Number of highly‑variable genes to keep for graph construction.
        ``None`` → use all genes.
    decay : float, default 1.0
        Kernel decay parameter for the affinity graph.
    knn_max : int or None, default None
        Upper bound on neighbours examined during graph construction.
        If ``None`` it is set to ``3 * knn``.
    random_state : int, RandomState or None, default None
        Seed for reproducible graph construction.
    n_jobs : int, default 2
        Number of parallel workers used by graphtools.
    verbose : bool, default False
        Print progress information.
    mix_alpha : float in [0, 1], default 0.0
        Weight of the raw counts in the final blend.
        ``0`` → pure diffusion output (recommended for best MSE).
    small_threshold : float or None, default 0.2
        After the inverse VST values below this threshold are set to
        exactly zero. ``None`` disables the hard‑thresholding.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix, ready for the evaluation
        functions provided in the challenge.
    """
    # ------------------------------------------------------------------
    # 0) Input handling – convert to dense float64
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 1) Store the original library size (sum of raw counts per cell)
    # ------------------------------------------------------------------
    raw_libsize = X_arr.sum(axis=1)   # shape (n_cells,)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform (Anscombe) + library‑size normalise
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)

    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=False
    )   # each cell now sums to 1.0

    # ------------------------------------------------------------------
    # 3) Select highly‑variable genes for graph construction
    # ------------------------------------------------------------------
    n_cells, n_genes = X_norm.shape
    if n_hvgs is None or n_hvgs >= n_genes:
        hvgs_idx = np.arange(n_genes)                 # use all genes
    else:
        # gene variance after VST‑normalisation (fast, works well)
        gene_var = np.var(X_norm, axis=0)
        hvgs_idx = np.argpartition(gene_var, -n_hvgs)[-n_hvgs:]
        hvgs_idx = np.sort(hvgs_idx)                  # deterministic order

    # ------------------------------------------------------------------
    # 4) Build the affinity graph on the HVG space
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm[:, hvgs_idx],
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )
    diff_op = graph.diff_op   # (n_cells, n_cells) diffusion operator

    # ------------------------------------------------------------------
    # 5) Diffuse the *full* normalised VST matrix
    # ------------------------------------------------------------------
    diffused_norm = _diffuse(diff_op, X_norm, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 6) Undo the Anscombe transform (still in library‑size normalised space)
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused_norm)

    # ------------------------------------------------------------------
    # 7) Rescale each cell to its original raw library size
    # ------------------------------------------------------------------
    imputed = _scale_to_original_library(imputed_norm, raw_libsize)

    # ------------------------------------------------------------------
    # 8) Optional mixing with the raw counts (bias–variance trade‑off)
    # ------------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 9) Hard‑threshold very small values (remove spurious noise)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 10) Final safety – non‑negative and correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
