# ----------------------------------------------------------------------
#  Imports (allowed libraries only)
# ----------------------------------------------------------------------
from __future__ import annotations

import numpy as np
import scipy.sparse  # used implicitly by graphtools
import graphtools
import scprep
import scprep.utils
import scprep.normalize


# ----------------------------------------------------------------------
#  Helper functions (top‑level – no closures)
# ----------------------------------------------------------------------
def _anscombe_transform(X: np.ndarray, const: float = 3.0 / 8.0) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data:
        y = sqrt(x + 3/8)

    Parameters
    ----------
    X : ndarray, float64
        Raw count matrix (non‑negative).
    const : float, default 3/8
        The constant of the Anscombe transform.

    Returns
    -------
    Y : ndarray, float64
        Transformed matrix.
    """
    return np.sqrt(X + const)


def _inverse_anscombe_transform(
    Y: np.ndarray, const: float = 3.0 / 8.0, eps: float = 0.0
) -> np.ndarray:
    """
    Inverse of the Anscombe transform.
    If ``eps`` is supplied the transform is applied to ``Y + eps`` before squaring,
    which can be useful to avoid exact zeroes.

    Parameters
    ----------
    Y : ndarray, float64
        Data after diffusion (Anscombe‑space).
    const : float, default 3/8
        Same constant that was used in the forward transform.
    eps : float, default 0.0
        Small constant added before the final square (rarely needed).

    Returns
    -------
    X : ndarray, float64
        Approximation of the original counts (non‑negative).
    """
    if eps != 0.0:
        Y = Y + eps
    X = np.square(Y) - const
    # Numerical errors may produce tiny negatives
    X = np.maximum(X, 0.0)
    return X


def _rowwise_scale_to_target(
    X: np.ndarray, target: np.ndarray
) -> np.ndarray:
    """
    Scale each row of ``X`` so that its sum equals the corresponding entry in
    ``target``.  Rows that sum to zero are left as‑zero.

    Parameters
    ----------
    X : ndarray, shape (n_cells, n_genes)
        Matrix to be scaled.
    target : ndarray, shape (n_cells,)
        Desired row sums (library sizes).

    Returns
    -------
    X_scaled : ndarray, same shape as ``X``.
    """
    row_sums = X.sum(axis=1)
    # avoid division by zero – rows that are completely zero stay zero
    scale = np.where(row_sums > 0, target / row_sums, 0.0)
    return X * scale[:, None]


# ----------------------------------------------------------------------
#  Main denoiser
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    # diffusion hyper‑parameters
    knn: int = 15,
    t: int = 2,
    n_pca: int | None = 30,
    solver: str = "exact",  # "exact" (default) or "approximate"
    decay: float = 1.0,
    knn_max: int | None = None,
    # random seed / parallelism
    random_state: int | None = None,
    n_jobs: int = 2,
    # extra tricks
    gene_scaling: bool = True,
    eps: float = 0.0,  # tiny constant added before the final square‑root inversion
    blend: float = 0.5,  # weight of the imputed signal (0 → raw counts only)
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count data using a diffusion‑based (MAGIC) approach
    with **reversed normalisation order** and an Anscombe variance‑stabilising
    transform.  The returned matrix has the same shape as the input and can be
    fed directly to the competition's evaluation functions.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Standard MAGIC / graphtools parameters that control the k‑NN graph and
        diffusion operator.
    gene_scaling : bool, default True
        After the Anscombe transform each gene is divided by its mean (unit‑mean
        scaling).  This equalises gene‑wise variance and typically lowers MSE.
    eps : float, default 0.0
        Small constant added before the final square step (usually left at 0).
    blend : float in [0, 1], default 0.5
        ``blend`` = 1 returns the pure imputed matrix; ``blend`` = 0 returns the
        original raw counts.  Intermediate values linearly combine the two,
        helping to avoid over‑smoothing and improving MSE.
    verbose : bool, default False
        If True, progress messages are printed.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) counts.
    """
    # ------------------------------------------------------------------
    # 1) Input handling
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Convert (sparse) input to a dense float64 array
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # Original library sizes (row sums) – needed for the final re‑scaling step
    libsize = X_arr.sum(axis=1)

    # ------------------------------------------------------------------
    # 2) Anscombe variance‑stabilising transform (VST)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] applying Anscombe VST")
    X_vst = _anscombe_transform(X_arr)  # sqrt(x + 3/8)

    # ------------------------------------------------------------------
    # 3) Optional gene‑wise scaling (unit mean per gene)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise mean scaling")
        gene_means = X_vst.mean(axis=0)
        # Guard against zero‑mean genes (e.g. all‑zero columns)
        gene_means[gene_means == 0] = 1.0
        X_scaled = X_vst / gene_means
    else:
        gene_means = None
        X_scaled = X_vst

    # ------------------------------------------------------------------
    # 4) Build the affinity graph (graphtools does optional PCA internally)
    # ------------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] building graph (knn={knn}, n_pca={n_pca})")
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if (n_pca is not None and X_scaled.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 5) Choose the matrix on which diffusion is performed
    # ------------------------------------------------------------------
    if solver == "approximate":
        # PCA‑projected, normalised data (fast, slightly lossy)
        data = graph.data_nu
        if verbose:
            print("[magic_denoise] using approximate (PCA‑projected) diffusion")
    else:
        # Exact diffusion in the full‑dimensional space
        data = scprep.utils.to_array_or_spmatrix(graph.data)
        if verbose:
            print("[magic_denoise] using exact diffusion (full‑dimensional)")

    # ------------------------------------------------------------------
    # 6) Diffusion (repeated multiplication by the diffusion operator)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op               # row‑stochastic (sparse) matrix
    data_imputed = scprep.utils.toarray(data)

    if verbose:
        print(f"[magic_denoise] diffusion start (t={t})")
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print(f"  step {step + 1}/{t}, mean(row‑sum)={data_imputed.mean(axis=1).mean():.4f}")

    # ------------------------------------------------------------------
    # 7) If we used the PCA‑projected data, map back to gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        if verbose:
            print("[magic_denoise] inverse‑transforming back to gene space")
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 8) Undo gene‑wise scaling (if it was applied)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] reverting gene scaling")
        data_imputed = data_imputed * gene_means

    # ------------------------------------------------------------------
    # 9) Inverse Anscombe transform (square and subtract constant)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] applying inverse Anscombe transform")
    data_counts = _inverse_anscombe_transform(data_imputed, eps=eps)

    # ------------------------------------------------------------------
    # 10) Re‑apply original library sizes (row‑wise scaling)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] restoring original library sizes")
    data_counts = _rowwise_scale_to_target(data_counts, libsize)

    # ------------------------------------------------------------------
    # 11) Optional blending with the raw input to reduce over‑smoothing
    # ------------------------------------------------------------------
    if blend > 0.0:
        if verbose:
            print(f"[magic_denoise] blending raw counts (blend={blend:.2f})")
        data_counts = (1.0 - blend) * X_arr + blend * data_counts

    # ------------------------------------------------------------------
    # 12) Final safety checks – non‑negative, finite values only
    # ------------------------------------------------------------------
    denoised = np.maximum(data_counts, 0.0)
    denoised = np.nan_to_num(denoised, nan=0.0, posinf=0.0, neginf=0.0)

    if verbose:
        print("[magic_denoise] finished – shape:", denoised.shape)

    return denoised
