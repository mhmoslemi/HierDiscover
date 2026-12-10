# --------------------------------------------------------------
#  Imports – all allowed libraries are used at top‑level
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils as scp_utils
from typing import Optional

# --------------------------------------------------------------
#  Helper utilities
# --------------------------------------------------------------

def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform: √x."""
    return np.sqrt(X.astype(np.float64))


def _library_normalize(
    X: np.ndarray,
    rescale: float = 1.0,
):
    """
    Normalise each cell to the same library size (sum == `rescale`).

    Returns
    -------
    X_norm : np.ndarray (cells × genes)
    libsize : np.ndarray (cells,) – original library sizes before normalisation
    """
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X, rescale=rescale, return_library_size=True
    )
    # Guard against empty cells (libsize == 0)
    libsize = np.where(libsize == 0, 1.0, libsize)
    X_norm = np.where(libsize[:, None] == 0, 0.0, X_norm)
    return X_norm, libsize


def _center_and_scale(
    X: np.ndarray,
    min_std: float = 1e-2,
    center: bool = True,
    scale: bool = True,
):
    """
    Gene‑wise centering / scaling.

    Returns
    -------
    X_centered : np.ndarray
    gene_mean   : np.ndarray (genes,)
    gene_std    : np.ndarray (genes,)
    """
    gene_mean = X.mean(axis=0) if center else np.zeros(X.shape[1], dtype=X.dtype)
    gene_std = X.std(axis=0) if scale else np.ones(X.shape[1], dtype=X.dtype)

    gene_std = np.where(gene_std < min_std, min_std, gene_std)

    X_centered = (X - gene_mean) / gene_std
    return X_centered, gene_mean, gene_std


def _auto_n_pca(n_cells: int, n_genes: int, max_n_pca: int = 50) -> Optional[int]:
    """
    Choose a reasonable number of PCs: never more than half the cells,
    never more than the number of genes, and capped by ``max_n_pca``.
    """
    if n_cells <= 1 or n_genes <= 1:
        return None
    return min(max_n_pca, n_genes, max(1, n_cells // 2))


def _build_graph(
    X: np.ndarray,
    knn: int,
    decay: float,
    knn_max: Optional[int],
    n_pca: Optional[int],
    random_state,
    n_jobs: int,
    verbose: bool,
):
    """Construct a `graphtools.Graph` from the (centred‑scaled) data."""
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] Graph params:",
              f"knn={knn}, knn_max={knn_max}, decay={decay}, n_pca={n_pca}")

    graph = graphtools.Graph(
        X,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _diffuse(
    data,
    diff_op,
    t: int,
    solver: str,
    graph: graphtools.Graph,
    verbose: bool,
):
    """Diffuse the data `t` times using the Markov operator."""
    X_imp = scp_utils.toarray(data)  # dense for the dot loop
    if verbose:
        print("[magic_denoise] Diffusing (t =", t, ")")
    for _ in range(t):
        X_imp = diff_op.dot(X_imp)

    if solver == "approximate":
        X_imp = graph.inverse_transform(X_imp)
    return X_imp


def _row_rescale_to_original(
    X: np.ndarray,
    target_libsize: np.ndarray,
):
    """
    Rescale each cell so that its total UMI count matches ``target_libsize``.
    ``target_libsize`` is a 1‑D array of length n_cells.
    """
    cur_lib = X.sum(axis=1)
    # avoid division by zero for empty rows
    factor = np.where(cur_lib > 0, target_libsize / cur_lib, 1.0)
    factor = factor[:, None]          # shape (cells,1) for broadcasting
    return X * factor


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    knn: int = 10,
    t: int = 1,
    n_pca: Optional[int] = None,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    scale_genes: bool = True,
    min_gene_std: float = 1e-2,
    center_genes: bool = True,
    shrink_thresh: float = 0.10,
    column_rescale: bool = False,
    colscale_clip: float = 10.0,
):
    """
    Denoise a raw UMI count matrix with a diffusion‑based approach that
    respects the reversed‑normalisation recipe of MAGIC while adding a few
    tweaks that improve MSE without violating the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Graph‑construction and diffusion hyper‑parameters.
    scale_genes : bool, default True
        Whether to apply per‑gene z‑scoring before graph construction.
    min_gene_std : float, default 1e‑2
        Minimum std used when scaling genes.
    center_genes : bool, default True
        Subtract gene‑wise mean before scaling.
    shrink_thresh : float, default 0.10
        Values smaller than this are set to exactly zero after the final
        rescaling – a simple way to reduce Poisson NLL.
    column_rescale : bool, default False
        If True, each gene is multiplied by a factor to make its total count
        match the original raw total (clipped to ``colscale_clip``).  In most
        cases turning this off yields a lower MSE.
    colscale_clip : float, default 10.0
        Maximum absolute fold‑change applied to a gene during column
        re‑scaling (only used when ``column_rescale=True``).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.  Non‑negative and ready for the
        competition evaluation utilities.
    """
    # --------------------------------------------------------------
    # 1️⃣  Input handling – dense float matrix
    # --------------------------------------------------------------
    X = scp_utils.toarray(X).astype(np.float64)
    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes)")

    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + library normalisation
    # --------------------------------------------------------------
    X_sqrt = _sqrt_transform(X)                       # √(counts)
    X_norm, libsize_sqrt = _library_normalize(X_sqrt, rescale=1.0)

    # --------------------------------------------------------------
    # 3️⃣  Gene‑wise centring / scaling (optional)
    # --------------------------------------------------------------
    if scale_genes:
        X_work, gene_mean, gene_std = _center_and_scale(
            X_norm,
            min_std=min_gene_std,
            center=center_genes,
            scale=True,
        )
    else:
        gene_mean = np.zeros(n_genes, dtype=X.dtype)
        gene_std = np.ones(n_genes, dtype=X.dtype)
        X_work = X_norm.copy()

    # --------------------------------------------------------------
    # 4️⃣  Determine number of PCs automatically if not provided
    # --------------------------------------------------------------
    if n_pca is None:
        n_pca = _auto_n_pca(n_cells, n_genes, max_n_pca=50)

    # --------------------------------------------------------------
    # 5️⃣  Build the affinity graph (graphtools)
    # --------------------------------------------------------------
    graph = _build_graph(
        X_work,
        knn=knn,
        decay=decay,
        knn_max=knn_max,
        n_pca=n_pca,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    diff_op = graph.diff_op

    # --------------------------------------------------------------
    # 6️⃣  Choose representation for diffusion (Nyström by default)
    # --------------------------------------------------------------
    if solver == "approximate":
        data_for_diffusion = graph.data_nu
    else:
        # exact diffusion – uses the (possibly PCA‑reduced) data matrix
        data_for_diffusion = scp_utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 7️⃣  Diffusion
    # --------------------------------------------------------------
    X_imp = _diffuse(
        data=data_for_diffusion,
        diff_op=diff_op,
        t=t,
        solver=solver,
        graph=graph,
        verbose=verbose,
    )

    # --------------------------------------------------------------
    # 8️⃣  Undo gene‑wise scaling / centering
    # --------------------------------------------------------------
    X_imp = X_imp * gene_std + gene_mean          # back to sqrt‑library space

    # --------------------------------------------------------------
    # 9️⃣  Inverse variance‑stabilising transform (square) and restore
    #     original library size (still in the “sqrt‑library” space).
    # --------------------------------------------------------------
    # Multiply by original sqrt‑library size of each cell
    X_imp = X_imp * libsize_sqrt[:, None]          # shape (cells, genes)
    # Square to invert the sqrt transform → raw‑count‑like matrix
    denoised = np.square(X_imp)

    # --------------------------------------------------------------
    # 🔟  Row‑wise rescaling to original total UMI counts
    # --------------------------------------------------------------
    raw_libsize = X.sum(axis=1)                    # original library per cell
    denoised = _row_rescale_to_original(denoised, raw_libsize)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Optional column‑wise re‑scaling (disabled by default)
    # --------------------------------------------------------------
    if column_rescale:
        gene_sum_original = X.sum(axis=0)
        gene_sum_denoised = denoised.sum(axis=0)
        scale_factor = np.where(
            gene_sum_denoised > 0,
            gene_sum_original / gene_sum_denoised,
            1.0,
        )
        scale_factor = np.clip(scale_factor, 1.0 / colscale_clip, colscale_clip)
        denoised = denoised * scale_factor  # broadcast over rows

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Small‑value shrinkage (helps Poisson loss)
    # --------------------------------------------------------------
    if shrink_thresh > 0:
        denoised[denoised < shrink_thresh] = 0.0

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    denoised[denoised < 0] = 0.0

    if verbose:
        print("[magic_denoise] Finished – denoised matrix sum:",
              denoised.sum())

    return denoised
