# ==============================================================
#  Helper functions (top‑level, no closures / lambdas)
# ==============================================================

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse
import warnings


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

    # dense matrix‑power is cheap for <5 000 cells
    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix_power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        # sparse or large: iterative multiplication
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


def _select_hvgs_dispersion(X_norm: np.ndarray, n_hvgs: int) -> np.ndarray:
    """
    Select highly‑variable genes based on dispersion (variance / mean).

    This is more robust than a pure variance cut‑off because it down‑weights
    genes whose variance is simply due to high expression level.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Library‑size normalised data (rows sum to 1).
    n_hvgs : int
        Number of genes to keep.

    Returns
    -------
    np.ndarray
        Sorted integer indices of the selected genes.
    """
    # mean and variance across cells
    gene_means = X_norm.mean(axis=0)
    gene_vars = X_norm.var(axis=0)

    # add a tiny epsilon to avoid division by zero
    eps = 1e-12
    dispersion = gene_vars / (gene_means + eps)

    # pick top‑n_hvgs by dispersion
    if n_hvgs >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    idx = np.argpartition(dispersion, -n_hvgs)[-n_hvgs:]
    return np.sort(idx)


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
    mix_alpha: float = 0.02,
    small_threshold: float | None = None,
    metric: str = "cosine",
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an improved diffusion‑based (MAGIC) pipeline.

    The method follows the “reversed‑normalisation” trick that has been shown to
    give the best Poisson loss on PBMC data, but adds a few data‑driven
    enhancements:

    * HVG selection based on dispersion (variance / mean) rather than raw variance.
    * Cosine distance for the neighbour graph (more appropriate for compositional data).
    * Slightly deeper diffusion (`t=3` by default).
    * Optional hard‑thresholding (disabled by default – keeping tiny positive values
      prevents infinite Poisson loss).
    * Minimal floor (`1e‑8`) to guarantee a finite Poisson‑NLL.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn : int, default 30
        Number of neighbours for graph construction.
    t : int, default 3
        Number of diffusion steps (graph operator raised to the power ``t``).
    n_pca : int, default 100
        Number of principal components for the internal PCA used by ``graphtools.Graph``.
    n_hvgs : int or None, default 2000
        Number of highly‑variable genes to keep for the neighbour graph.
        ``None`` → use all genes.
    decay : float, default 1.0
        Decay parameter for the kernel (as in the original MAGIC code).
    knn_max : int or None, default None
        Upper bound on neighbour search; if ``None`` set to ``3*knn``.
    random_state : int, RandomState or None, default None
        Random seed for reproducible graph construction.
    n_jobs : int, default 2
        Number of parallel workers used by ``graphtools``.
    verbose : bool, default False
        Print progress information.
    mix_alpha : float in [0, 1], default 0.02
        Weight of the raw counts in the final blend (bias–variance trade‑off).
        ``0`` → pure diffusion output, ``1`` → original matrix.
    small_threshold : float or None, default None
        If not ``None``, values below this threshold are set to exactly zero
        after the inverse VST.  ``None`` disables hard‑thresholding.
    metric : str, default "cosine"
        Distance metric for the neighbour graph (e.g. ``"euclidean"``,
        ``"cosine"``, ``"manhattan"``).  Cosine works well on library‑size
        normalised data.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix, ready for the challenge
        evaluation functions.
    """
    # ------------------------------------------------------------------
    # 1) Convert input to dense float64 array (scprep handles sparse)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform (Anscombe) + library‑size normalise
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)

    # ``library_size_normalize`` returns a matrix that sums to 1 per cell
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # libsize shape (n_cells,)

    # ------------------------------------------------------------------
    # 3) Select highly‑variable genes (dispersion based)
    # ------------------------------------------------------------------
    n_cells, n_genes = X_norm.shape
    if n_hvgs is None or n_hvgs >= n_genes:
        hvgs_idx = np.arange(n_genes)                 # use all genes
    else:
        hvgs_idx = _select_hvgs_dispersion(X_norm, n_hvgs)

    # ------------------------------------------------------------------
    # 4) Build the affinity graph on the HVG space
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Graph expects data with rows = cells, columns = features.
    # We feed the normalised VST representation restricted to HVGs.
    if verbose:
        print("[magic_denoise] building graph (knn=%d, metric=%s) ..." % (knn, metric))

    graph = graphtools.Graph(
        X_norm[:, hvgs_idx],
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op          # (n_cells, n_cells) diffusion operator

    # ------------------------------------------------------------------
    # 5) Diffuse the *full* normalised VST matrix (not the low‑rank approx)
    # ------------------------------------------------------------------
    diffused_norm = _diffuse(diff_op, X_norm, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 6) Undo the Anscombe transform (still in library‑size normalised space)
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused_norm)

    # ------------------------------------------------------------------
    # 7) Restore each cell to its original (Anscombe) library size
    # ------------------------------------------------------------------
    # libsize has shape (n_cells,); broadcast multiply across genes
    imputed = imputed_norm * libsize[:, None]

    # ------------------------------------------------------------------
    # 8) Optional mixing with the raw counts (bias–variance trade‑off)
    # ------------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 9) Hard‑threshold very small values (if requested)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 10) Numerical safety – non‑negative, tiny floor for Poisson NLL,
    #     correct dtype
    # ------------------------------------------------------------------
    eps = 1e-8
    denoised_X = np.maximum(imputed, eps).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – shape:", denoised_X.shape,
              "total sum:", denoised_X.sum())

    return denoised_X
