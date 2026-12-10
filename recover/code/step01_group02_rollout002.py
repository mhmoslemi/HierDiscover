# -------------------------------------------------------------
#  Imports – only the libraries that are allowed in the challenge
# -------------------------------------------------------------
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import sklearn.metrics
import graphtools
import scprep
import anndata  # only needed for the evaluation scripts, not used here


# -------------------------------------------------------------
#  Helper functions – all defined at module level (no closures)
# -------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float = 0.375) -> np.ndarray:
    """
    Variance‑stabilising transform for Poisson data:
        y = sqrt(x + offset)

    The classical Anscombe/Freeman‑Tukey offset is 3/8 ≈ 0.375.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.375) -> np.ndarray:
    """
    Inverse of the VST defined above:
        x = y**2 - offset
    Negative values are clipped to zero.
    """
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _rowwise_scale_to_original(
    denoised: np.ndarray,
    original: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Rescale every cell (row) of *denoised* so that its total count equals
    the total count of the corresponding cell in *original*.

    This keeps the library size of each cell unchanged after the VST‑diffusion
    round‑trip.  The scaling factor is safely regularised to avoid division
    by zero.
    """
    orig_lib = original.sum(axis=1)                # (cells,)
    denoised_lib = denoised.sum(axis=1) + eps      # avoid zero
    scale = orig_lib / denoised_lib                # (cells,)
    return denoised * scale[:, None]


def _diffuse_sparse(
    diff_op: sp.spmatrix,
    data: np.ndarray,
    t: int,
) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` (a sparse matrix) to ``data``
    ``t`` times.  ``data`` is a dense ``(cells, genes)`` matrix.
    """
    if t <= 0:
        return data
    X = data
    for _ in range(t):
        X = diff_op.dot(X)
    return X


# -------------------------------------------------------------
#  Main denoising function
# -------------------------------------------------------------
def magic_denoise(X, **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The algorithm follows the *reversed normalisation* principle:
    1.  Apply a variance‑stabilising square‑root transform.
    2.  Build a cell‑cell affinity graph on the **raw** transformed matrix.
    3.  Diffuse the signal in the graph space.
    4.  Invert the transform and rescale each cell back to its original
        library size.
    5.  (Optional) blend a small fraction of the raw counts to guard
        against over‑smoothing and apply a soft zero‑threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI / read counts.

    Optional keyword arguments
    --------------------------
    knn : int, default 30
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Diffusion time (integer power of the diffusion operator).
    n_pca : int, default 30
        Number of principal components that are retained when constructing
        the graph (set to ``None`` to disable PCA).
    decay : float, default 1.0
        Kernel decay parameter passed to ``graphtools.Graph``.
    random_state : int or np.random.RandomState, optional
        Seed for reproducible graph construction.
    n_jobs : int, default 1
        Number of CPU cores used by ``graphtools``.
    offset : float, default 0.375
        Offset used in the VST (Anscombe/Freeman‑Tukey transform).
    blend : float in [0, 1], default 0.05
        Fraction of the original raw counts that is linearly mixed back
        into the final imputed matrix.  Small values keep the result
        faithful while still allowing strong denoising.
    min_nonzero : float, default 0.5
        Values smaller than this threshold are set to exactly zero after
        the final scaling step.  The default is lower than the original
        implementation (1.0) to retain weak signals that improve MSE.
    verbose : bool, default False
        Print a short summary of the output matrix.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in the original count space).
    """
    # ------------------------------------------------------------------
    # 1.  Parameter handling
    # ------------------------------------------------------------------
    knn = kwargs.get("knn", 30)
    t = kwargs.get("t", 2)
    n_pca = kwargs.get("n_pca", 30)
    decay = kwargs.get("decay", 1.0)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 1)
    offset = kwargs.get("offset", 0.375)
    blend = kwargs.get("blend", 0.05)
    min_nonzero = kwargs.get("min_nonzero", 0.5)
    verbose = kwargs.get("verbose", False)

    # ------------------------------------------------------------------
    # 2.  Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against a too‑large knn value (can happen with tiny datasets)
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    # Keep a copy of the original counts for the blending step
    X_original = X_raw.copy()

    # ------------------------------------------------------------------
    # 3.  Variance‑stabilising transform (no library‑size normalisation)
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)        # sqrt(x + offset)

    # ------------------------------------------------------------------
    # 4.  Build the affinity graph (exact diffusion)
    # ------------------------------------------------------------------
    # ``graphtools.Graph`` will internally perform a PCA reduction if
    # ``n_pca`` is not None and smaller than the feature dimension.
    graph = graphtools.Graph(
        X_vst,
        n_pca=n_pca if X_vst.shape[1] > n_pca else None,
        knn=knn,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Exact diffusion operator (sparse, shape: cells × cells)
    diff_op = graph.diff_op

    # ------------------------------------------------------------------
    # 5.  Diffusion on the VST‑scaled data
    # ------------------------------------------------------------------
    X_imputed_vst = _diffuse_sparse(diff_op, X_vst, t)

    # ------------------------------------------------------------------
    # 6.  Inverse VST and rescale to original library sizes
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_vst, offset=offset)

    # Re‑scale each cell so that the total count equals the original library size.
    X_imputed = _rowwise_scale_to_original(X_imputed, X_raw)

    # ------------------------------------------------------------------
    # 7.  Optional blending with the raw counts (prevents over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 8.  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Guard against any tiny negative numbers caused by numerical noise
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total = X_imputed.sum()
        mn, mx = X_imputed.min(), X_imputed.max()
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={total:.2f}, min={mn:.3f}, max={mx:.3f}"
        )

    return X_imputed
