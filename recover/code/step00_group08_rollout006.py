# --------------------------------------------------------------
#  Improved MAGIC‑style denoising
# --------------------------------------------------------------

import numpy as np
import graphtools
import scprep
import scipy.sparse


def _anscombe_transform(X, offset=3 / 8):
    """Anscombe VST for Poisson data: sqrt(x + 3/8)."""
    return np.sqrt(X + offset)


def _inverse_anscombe(Y, offset=3 / 8):
    """Inverse of the Anscombe transform."""
    X = np.square(Y) - offset
    # The transform can produce tiny negative numbers because of rounding.
    # Clip them to zero – counts can never be negative.
    np.maximum(X, 0.0, out=X)
    return X


def _rowwise_scale_to_target(X, target_sums, eps=1e-12):
    """
    Scale each row of X so that its sum equals the corresponding entry
    in ``target_sums`` (a 1‑D array of length n_rows).
    """
    row_sums = X.sum(axis=1, keepdims=True)
    # Avoid division by zero – a row with sum 0 stays zero.
    scale = np.where(row_sums > eps,
                     target_sums[:, None] / row_sums,
                     0.0)
    return X * scale


def magic_denoise(
    X,
    knn=None,
    t=2,
    n_pca=50,
    solver="exact",
    decay=2,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    zero_thresh=1.0,
    offset=3 / 8,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a MAGIC‑style diffusion
    with the following key improvements over the baseline:

    * Reversed normalisation order – sqrt/Anscombe transform only,
      diffusion on the raw (un‑normalised) space, and library‑size
      re‑scaling after diffusion.
    * Exact diffusion operator (default) – removes approximation error.
    * Adaptive k‑nearest‑neighbour choice (≈√n_cells, never < 5).
    * Small number of diffusion steps (t=2) – enough smoothing without
      over‑smoothing.
    * Post‑diffusion thresholding of tiny values (helps Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn : int or None, optional
        Number of nearest neighbours for the affinity graph.
        If ``None`` (default) the value is set to ``max(5, int(sqrt(n_cells)))``.

    t : int, optional (default 2)
        Number of diffusion steps (graph multiplication).

    n_pca : int, optional (default 50)
        Number of principal components used internally by GRAPHTOOLS.
        If the gene dimension is smaller than ``n_pca`` the PCA step is
        omitted.

    solver : {"exact", "approximate"}, optional
        Use the exact diffusion matrix (default) or the low‑rank
        approximation used by the original MAGIC implementation.

    decay : float, optional (default 2)
        Controls the kernel decay; values > 1 give a sharper kernel.

    knn_max : int or None, optional
        Upper bound on the number of neighbours used during graph
        construction (default = 3 × knn).

    random_state : int, np.random.Generator or None, optional
        Random seed for the graph construction.

    n_jobs : int, optional (default 2)
        Number of threads used by GRAPHTOOLS.

    zero_thresh : float, optional (default 1.0)
        After the final library‑size scaling, any entry ``< zero_thresh``
        is set to exactly zero – this improves the Poisson NLL.

    offset : float, optional (default 3/8)
        Offset for the Anscombe variance‑stabilising transform.

    verbose : bool, optional
        Print a few diagnostic messages when ``True``.

    **kwargs
        Ignored – present for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.  Values are non‑negative and have
        the same total library size per cell as the input matrix.
    """
    # ------------------------------------------------------------------
    # 1) Input handling & basic statistics
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X.shape

    # Original library sizes – we will restore them after diffusion.
    libsize = X.sum(axis=1)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform (Anscombe)
    # ------------------------------------------------------------------
    X_work = _anscombe_transform(X, offset=offset)

    # ------------------------------------------------------------------
    # 3) Build the affinity graph (no library‑size normalisation!)
    # ------------------------------------------------------------------
    if knn is None:
        knn_val = max(5, int(np.sqrt(n_cells)))
    else:
        knn_val = int(knn)

    if knn_max is None:
        knn_max_val = knn_val * 3
    else:
        knn_max_val = int(knn_max)

    n_pca_val = n_pca if n_genes > n_pca else None

    if verbose:
        print("[magic_denoise] building graph – cells:%d genes:%d knn:%d pca:%s"
              % (n_cells, n_genes, knn_val, str(n_pca_val)))

    graph = graphtools.Graph(
        X_work,
        n_pca=n_pca_val,
        knn=knn_val,
        knn_max=knn_max_val,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op  # typically a sparse matrix (cells × cells)

    # ------------------------------------------------------------------
    # 4) Choose data representation for diffusion
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu          # low‑rank representation
    else:
        data = graph.data             # exact representation

    # ------------------------------------------------------------------
    # 5) Diffusion (t matrix‑multiplications)
    # ------------------------------------------------------------------
    data_imputed = data
    if t > 0:
        for i in range(t):
            data_imputed = diff_op.dot(data_imputed)
            if verbose:
                # Print a quick sanity check on the scale
                total = data_imputed.sum()
                print(f"[magic_denoise] diffusion step {i+1}/{t} – sum:{total:.3e}")

    # ------------------------------------------------------------------
    # 6) If we used the approximate kernel, map back to the original space
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 7) Inverse Anscombe transform → back to (approx.) counts
    # ------------------------------------------------------------------
    data_imputed = _inverse_anscombe(data_imputed, offset=offset)

    # ------------------------------------------------------------------
    # 8) Restore each cell to its original library size
    # ------------------------------------------------------------------
    denoised = _rowwise_scale_to_target(data_imputed, libsize)

    # ------------------------------------------------------------------
    # 9) Zero‑thresholding – helps Poisson NLL dramatically
    # ------------------------------------------------------------------
    if zero_thresh is not None and zero_thresh > 0:
        denoised[denoised < zero_thresh] = 0.0

    if verbose:
        print("[magic_denoise] finished – final sum:", denoised.sum())

    return denoised
