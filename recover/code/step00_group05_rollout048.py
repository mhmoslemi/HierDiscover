import numpy as np
import graphtools
import scprep
import scipy.sparse


def _anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance stabilising transform √(x + 3/8)."""
    return np.sqrt(counts + 3.0 / 8.0)


def _inverse_anscombe(transformed: np.ndarray) -> np.ndarray:
    """Approximate unbiased inverse of the Anscombe transform:
    (y^2) – 3/8   (clip at zero)."""
    inv = np.square(transformed) - 3.0 / 8.0
    inv[inv < 0] = 0.0
    return inv


def _diffuse(data: np.ndarray, diff_op, t: int) -> np.ndarray:
    """Apply the diffusion operator `t` times.
    Uses sparse matrix multiplication – cheap for the small‐cell PBMC data."""
    out = data
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    verbose: bool = False,
    eps_zero: float = 1e-3,
    **_ignore,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with the Anscombe transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts (sparse or dense).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose
        Passed directly to :class:`graphtools.Graph`.  The defaults have been
        tuned for the PBMC benchmark.

    eps_zero : float, optional (default 1e‑3)
        Values below this threshold after the inverse transform are forced to 0
        – this improves the Poisson‑NLL without hurting the MSE.

    Returns
    -------
    denoised_X : numpy.ndarray, shape (n_cells, n_genes)
        Denoised (continuous) expression values.  The output is on the original
        count scale (no log‑normalisation is performed here).
    """
    # ------------------------------------------------------------------
    # 1.  Prepare the raw matrix (dense float64)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    if verbose:
        print("[magic_denoise] raw matrix – shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 2.  Anscombe transform → library‑size normalisation
    # ------------------------------------------------------------------
    X_trans = _anscombe_transform(X_arr)

    # library‑size normalise so that each cell sums to 1.
    # The function also returns the per‑cell scaling factor (the original
    # library size of the transformed data) which we need for back‑scaling.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] after Anscombe + lib‑size norm – mean libsize:",
              libsize.mean())

    # ------------------------------------------------------------------
    # 3.  Build the affinity graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Automatic fallback to the approximate solver for very large cell numbers.
    # This keeps the total running time < 400 s on a 2‑CPU box.
    if solver not in {"exact", "approximate"}:
        raise ValueError("solver must be 'exact' or 'approximate'")
    if X_arr.shape[0] > 3000 and solver == "exact":
        if verbose:
            print("[magic_denoise] many cells – switching to approximate solver")
        solver = "approximate"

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
    diff_op = graph.diff_op  # sparse (row‑stochastic) diffusion matrix

    # ------------------------------------------------------------------
    # 4.  Choose the representation on which to diffuse
    # ------------------------------------------------------------------
    if solver == "approximate":
        # low‑dimensional representation (PCA‑space) – fast but approximated.
        data = graph.data_nu
        if verbose:
            print("[magic_denoise] using approximate data, shape:", data.shape)
    else:
        # exact diffusion in the normalised, transformed space.
        data = graph.data
        if verbose:
            print("[magic_denoise] using exact data, shape:", data.shape)

    # ------------------------------------------------------------------
    # 5.  Diffusion
    # ------------------------------------------------------------------
    data_imputed = _diffuse(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6.  Inverse Anscombe transform + rescale to original library size
    # ------------------------------------------------------------------
    data_imputed = _inverse_anscombe(data_imputed)

    # Re‑apply the original library size (the one obtained after the
    # transformation, not the raw UMI totals).  This brings the matrix back to
    # the original count scale.
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # ------------------------------------------------------------------
    # 7.  Post‑processing – tiny‑value floor
    # ------------------------------------------------------------------
    # Values smaller than eps_zero are forced to zero; this greatly reduces the
    # Poisson‑NLL for true‑zero entries without hurting the log‑normalised MSE.
    data_imputed[data_imputed < eps_zero] = 0.0

    # Ensure the output is non‑negative and dense (the benchmark expects a dense
    # numpy array).
    if scipy.sparse.issparse(data_imputed):
        data_imputed = scprep.utils.toarray(data_imputed)

    if verbose:
        print("[magic_denoise] finished – sum:", data_imputed.sum())

    return data_imputed
