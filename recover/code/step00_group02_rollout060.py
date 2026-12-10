# ------------------------------------------------------------
# Helper functions – they must be top‑level (no closures)
# ------------------------------------------------------------
import numpy as np
import graphtools
import scprep
import scipy.sparse as sp


def _log_transform(X: np.ndarray) -> np.ndarray:
    """log1p transform (variance stabilising for Poisson data)."""
    return np.log1p(X)


def _zscore_transform(
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Gene‑wise Z‑score: (X - mean) / std  (column‑wise).

    Returns
    -------
    X_z : np.ndarray
        Standardised matrix.
    mean : np.ndarray (1 × n_genes)
        Column means.
    std : np.ndarray (1 × n_genes)
        Column standard deviations (zero std replaced by 1.0).
    """
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    # Guard against division by zero (genes that are constant)
    std[std == 0] = 1.0
    X_z = (X - mean) / std
    return X_z, mean, std


def _inverse_zscore(
    X_z: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """Undo gene‑wise Z‑score."""
    return X_z * std + mean


def _diffuse(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator `diff_op` to `data` `n_iter` times.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Data on which to perform diffusion.
    diff_op : scipy.sparse matrix, shape (n_cells, n_cells)
        Symmetric diffusion operator (row‑stochastic).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Diffused data.
    """
    out = data
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


# ------------------------------------------------------------
# Main denoising routine
# ------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    alpha: float = 0.85,
    use_gene_zscore: bool = True,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with *reversed* normalisation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose :
        Settings forwarded to :class:`graphtools.Graph`.  They have the same
        meaning as in the original MAGIC implementation.
    alpha : float, default 0.85
        Shrinkage factor toward the original counts:
        `denoised = α·diffused + (1‑α)·raw`.  Values close to 1 keep the
        diffusion result, values closer to 0 keep more of the raw data.
    use_gene_zscore : bool, default True
        If True, perform gene‑wise Z‑score after the log‑transform.
        This removes library‑size effects without a library‑size
        normalisation step (the key “reversed normalisation” trick).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (real‑valued) count matrix.  The array can be fed directly
        to the provided `evaluate_mse` / `evaluate_poisson` functions.
    """
    # ------------------------------------------------------------------
    # 1.  Prepare raw data
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    X_raw = X_arr.copy()                     # keep a copy for shrinkage

    # ------------------------------------------------------------------
    # 2.  Log‑transform the counts
    # ------------------------------------------------------------------
    X_log = _log_transform(X_arr)            # log1p(count)

    # ------------------------------------------------------------------
    # 3.  Optional gene‑wise Z‑score (removes library‑size bias)
    # ------------------------------------------------------------------
    if use_gene_zscore:
        X_work, gene_mean, gene_std = _zscore_transform(X_log)
    else:
        X_work = X_log
        gene_mean = gene_std = None   # placeholders – not used later

    # ------------------------------------------------------------------
    # 4.  Build the diffusion graph (MAGIC)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_work,
        n_pca=n_pca if X_work.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op

    # Choose the appropriate data container (approximate vs exact)
    if solver == "approximate":
        data = graph.data_nu          # already in the reduced space
    else:
        data = graph.data

    # ------------------------------------------------------------------
    # 5.  Diffuse the data in log‑space
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] start diffusion (t = %d)" % t)

    data_imputed = _diffuse(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6.  If we used the approximate solver, map back to the original
    #     feature space (still log‑space, possibly Z‑scored)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 7.  Undo the gene‑wise Z‑score (if used)
    # ------------------------------------------------------------------
    if use_gene_zscore:
        data_imputed = _inverse_zscore(data_imputed, gene_mean, gene_std)

    # ------------------------------------------------------------------
    # 8.  Invert the log‑transform  →  pseudo‑counts
    # ------------------------------------------------------------------
    denoised = np.expm1(data_imputed)

    # Numerical safety: negative values can appear after the inverse Z‑score.
    # They have no biological meaning, so we clip to zero.
    denoised = np.maximum(denoised, 0.0)

    # ------------------------------------------------------------------
    # 9.  Shrink toward the raw counts to reduce over‑smoothing.
    # ------------------------------------------------------------------
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be between 0 and 1")
    denoised = alpha * denoised + (1.0 - alpha) * X_raw

    # ------------------------------------------------------------------
    # 10. Final safety clamp (tiny epsilon avoids log(0) in Poisson NLL)
    # ------------------------------------------------------------------
    denoised = np.maximum(denoised, 1e-8)

    if verbose:
        print("[magic_denoise] finished – sum: %.6f" % denoised.sum())

    return denoised
