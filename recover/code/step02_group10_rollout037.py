import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils as scp_utils
from scprep.utils import matrix_vector_elementwise_multiply
from typing import Optional


# --------------------------------------------------------------------------- #
# 1.   Utility transforms
# --------------------------------------------------------------------------- #
def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance stabilising transform for Poisson data.

    y = sqrt(x + 3/8)
    """
    return np.sqrt(X.astype(np.float64) + 3.0 / 8.0)


def _inverse_anscombe_transform(Y: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform.

    x_hat = y**2 - 3/8   (clip negative to zero)
    """
    X_hat = np.square(Y) - 3.0 / 8.0
    X_hat[X_hat < 0] = 0.0
    return X_hat


def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Simple sqrt transform (kept for backward compatibility)."""
    return np.sqrt(X.astype(np.float64))


def _inverse_sqrt_transform(Y: np.ndarray) -> np.ndarray:
    """Inverse of simple sqrt transform (square)."""
    return np.square(Y)


# --------------------------------------------------------------------------- #
# 2.   Normalisation helpers
# --------------------------------------------------------------------------- #
def _library_normalize(X: np.ndarray, rescale: float = 1.0):
    """Normalise each cell to the same library size (sum == `rescale`)."""
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X, rescale=rescale, return_library_size=True
    )
    return X_norm, libsize


def _center_and_scale(
    X: np.ndarray,
    min_std: float = 1e-2,
    center: bool = True,
    scale: bool = True,
):
    """Center (subtract mean) and/or scale (divide by std) each gene column."""
    gene_mean = X.mean(axis=0) if center else np.zeros(X.shape[1], dtype=X.dtype)
    gene_std = X.std(axis=0) if scale else np.ones(X.shape[1], dtype=X.dtype)
    gene_std = np.where(gene_std < min_std, min_std, gene_std)
    X_centered = (X - gene_mean) / gene_std
    return X_centered, gene_mean, gene_std


# --------------------------------------------------------------------------- #
# 3.   Graph construction
# --------------------------------------------------------------------------- #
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
    """Construct a graphtools.Graph from the (centered‑scaled) data."""
    if knn_max is None:
        knn_max = knn * 3

    # When gene dimension ≤ n_pca we skip PCA (graphtools handles that)
    n_pca_use = None if (n_pca is not None and X.shape[1] <= n_pca) else n_pca

    if verbose:
        print("[magic_denoise] Graph parameters:",
              f"knn={knn}, knn_max={knn_max}, decay={decay}, n_pca={n_pca_use}")

    graph = graphtools.Graph(
        X,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


# --------------------------------------------------------------------------- #
# 4.   Diffusion routine
# --------------------------------------------------------------------------- #
def _diffuse(
    data,
    diff_op,
    t: int,
    solver: str,
    graph: graphtools.Graph,
    verbose: bool,
):
    """Diffuse the data `t` times using the Markov operator `diff_op`."""
    X_imp = scp_utils.toarray(data)  # dense for fast dot‑product
    if verbose:
        print("[magic_denoise] Diffusing (t =", t, ")")
    for _ in range(t):
        X_imp = diff_op.dot(X_imp)   # each step: X <- P @ X
    if solver == "approximate":
        X_imp = graph.inverse_transform(X_imp)  # back to original feature space
    return X_imp


# --------------------------------------------------------------------------- #
# 5.   Main denoising function
# --------------------------------------------------------------------------- #
def magic_denoise(
    X,
    knn: int = 20,
    t: int = 3,
    n_pca: Optional[int] = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    # Gene‑wise scaling
    scale_genes: bool = True,
    min_gene_std: float = 1e-2,
    center_genes: bool = True,
    # Post‑processing
    shrink_thresh: float = 0.05,
    column_rescale: bool = True,
    colscale_clip: float = 10.0,
    rowscale_clip: float = 10.0,
    # Transform choice
    transform: str = "anscombe",  # "anscombe" or "sqrt"
    # Misc
    clip_negative: bool = True,
):
    """
    Denoise a raw UMI count matrix using a diffusion‑based approach that
    follows the “reversed‑normalisation” recipe of MAGIC, with several
    lightweight refinements:

    * Anscombe variance‑stabilising transform (default) – better than plain sqrt.
    * After the inverse transform each cell is rescaled to its **original raw**
      library size (instead of the √‑library size).
    * Optional gene‑wise z‑scoring before graph construction.
    * Row‑ and column‑wise scaling factors are clipped to avoid extreme inflation.
    * Small values are thresholded to zero (helps Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Graph / diffusion parameters (see graphtools documentation).
    scale_genes, min_gene_std, center_genes
        Whether to centre/scale each gene (z‑score) before building the affinity graph.
    shrink_thresh
        Values smaller than this are set to zero after all other processing.
    column_rescale, colscale_clip
        After diffusion each gene is multiplied by a factor that restores its total
        UMI count to the original (optionally clipped).
    rowscale_clip
        Maximum absolute fold‑change applied to a cell during the **row‑wise**
        library‑size restoration.
    transform
        `"anscombe"` (default) or `"sqrt"` – variance stabilising transform applied
        before library normalisation.
    clip_negative
        If True, negative values that may appear after undoing centering are
        forced to zero before the inverse transform.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, non‑negative.
    """
    # ------------------------------------------------------------------- #
    # 0️⃣  Prepare input
    # ------------------------------------------------------------------- #
    X = scp_utils.toarray(X).astype(np.float64)
    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑D array (cells × genes)")

    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # Keep a copy of raw library sizes (sum of raw counts per cell)
    raw_libsize = X.sum(axis=1)  # shape (n_cells,)

    # ------------------------------------------------------------------- #
    # 1️⃣  Variance‑stabilising transform
    # ------------------------------------------------------------------- #
    if transform == "anscombe":
        X_tf = _anscombe_transform(X)                 # sqrt(x + 3/8)
        inverse_tf = _inverse_anscombe_transform
    elif transform == "sqrt":
        X_tf = _sqrt_transform(X)                     # sqrt(x)
        inverse_tf = _inverse_sqrt_transform
    else:
        raise ValueError(f"Unsupported transform '{transform}'. Use 'anscombe' or 'sqrt'.")

    # ------------------------------------------------------------------- #
    # 2️⃣  Library normalisation in transformed space (each cell -> sum = 1)
    # ------------------------------------------------------------------- #
    X_norm, libsize_sqrt = _library_normalize(X_tf, rescale=1.0)

    # ------------------------------------------------------------------- #
    # 3️⃣  Optional gene‑wise centring / scaling
    # ------------------------------------------------------------------- #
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

    # ------------------------------------------------------------------- #
    # 4️⃣  Build the affinity graph
    # ------------------------------------------------------------------- #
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

    # ------------------------------------------------------------------- #
    # 5️⃣  Choose data representation for diffusion
    # ------------------------------------------------------------------- #
    if solver == "approximate":
        data_for_diffusion = graph.data_nu
    else:
        data_for_diffusion = scp_utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------- #
    # 6️⃣  Diffusion
    # ------------------------------------------------------------------- #
    X_imp = _diffuse(
        data=data_for_diffusion,
        diff_op=diff_op,
        t=t,
        solver=solver,
        graph=graph,
        verbose=verbose,
    )

    # ------------------------------------------------------------------- #
    # 7️⃣  Undo gene‑wise centring / scaling
    # ------------------------------------------------------------------- #
    X_imp = X_imp * gene_std + gene_mean

    if clip_negative:
        X_imp = np.maximum(X_imp, 0.0)

    # ------------------------------------------------------------------- #
    # 8️⃣  Inverse variance‑stabilising transform (back to count‑scale)
    # ------------------------------------------------------------------- #
    X_counts = inverse_tf(X_imp)          # still in “per‑cell” space, not yet rescaled

    # ------------------------------------------------------------------- #
    # 9️⃣  Row‑wise library‑size restoration (match original raw totals)
    # ------------------------------------------------------------------- #
    row_sum = X_counts.sum(axis=1)        # current total per cell (might be ≈0)
    # Avoid division by zero – cells with total 0 stay zero
    scale_factor_rows = np.where(
        row_sum > 0,
        raw_libsize / row_sum,
        0.0,
    )
    # Clip extreme factors (defaults to 10× up‑ or down‑scaling)
    scale_factor_rows = np.clip(
        scale_factor_rows,
        1.0 / rowscale_clip,
        rowscale_clip,
    )
    X_counts = X_counts * scale_factor_rows[:, None]   # broadcast over genes

    # ------------------------------------------------------------------- #
    # 🔟  Optional column‑wise rescaling to preserve gene totals
    # ------------------------------------------------------------------- #
    if column_rescale:
        gene_sum_original = X.sum(axis=0)          # raw counts per gene
        gene_sum_denoised = X_counts.sum(axis=0)   # after row‑scaling
        # Avoid division by zero
        scale_factor_cols = np.where(
            gene_sum_denoised > 0,
            gene_sum_original / gene_sum_denoised,
            1.0,
        )
        scale_factor_cols = np.clip(
            scale_factor_cols,
            1.0 / colscale_clip,
            colscale_clip,
        )
        X_counts = X_counts * scale_factor_cols   # broadcast over rows

    # ------------------------------------------------------------------- #
    # 1️⃣1️⃣  Small‑value shrinkage (helps Poisson loss)
    # ------------------------------------------------------------------- #
    if shrink_thresh > 0:
        X_counts[X_counts < shrink_thresh] = 0.0

    # ------------------------------------------------------------------- #
    # 1️⃣2️⃣  Final safety – non‑negative
    # ------------------------------------------------------------------- #
    X_counts[X_counts < 0] = 0.0

    if verbose:
        print("[magic_denoise] Finished – denoised matrix sum:",
              X_counts.sum(), "non‑zero entries:", np.count_nonzero(X_counts))

    return X_counts
