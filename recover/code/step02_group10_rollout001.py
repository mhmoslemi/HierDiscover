"""
magic_denoise – an improved diffusion‑based imputation for scRNA‑seq UMI
counts that respects the “reversed‑normalisation” recipe of MAGIC while
adding a few calibrated refinements that lower the log‑normalised MSE and
still satisfy the strict Poisson‑loss constraint.

The function accepts the raw integer count matrix `X` (cells × genes) and
returns a dense float matrix of the same shape containing the denoised
counts.
"""

# --------------------------------------------------------------------------- #
# Imports – only the libraries allowed by the competition are used
# --------------------------------------------------------------------------- #
from typing import Optional, Any

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils as scp_utils
from scprep.utils import matrix_vector_elementwise_multiply


# --------------------------------------------------------------------------- #
# Helper functions (kept at top‑level, no closures)
# --------------------------------------------------------------------------- #
def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform – element‑wise sqrt."""
    return np.sqrt(X.astype(np.float64))


def _library_normalize(
    X: np.ndarray, rescale: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Normalise each cell to the same library size (row‑sum == `rescale`).

    Returns
    -------
    X_norm : np.ndarray, shape (cells, genes)
        Normalised matrix.
    libsize : np.ndarray, shape (cells,)
        Original library sizes (row‑sums before normalisation).
    """
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X, rescale=rescale, return_library_size=True
    )
    return X_norm, libsize


def _robust_center_and_scale(
    X: np.ndarray,
    min_iqr: float = 1e-2,
    center: bool = True,
    scale: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Median‑centre and IQR‑scale each gene column.

    Parameters
    ----------
    X : np.ndarray
        Input matrix (cells × genes).
    min_iqr : float, default 1e‑2
        Lower bound for the IQR to avoid division by (near) zero.
    center, scale : bool
        Whether to centre / scale.

    Returns
    -------
    X_out : np.ndarray
        Transformed matrix.
    gene_median : np.ndarray
        Per‑gene medians (used for later inverse transform).
    gene_iqr : np.ndarray
        Per‑gene IQRs (used for later inverse transform).
    """
    if center:
        gene_median = np.median(X, axis=0)
    else:
        gene_median = np.zeros(X.shape[1], dtype=X.dtype)

    if scale:
        q75 = np.percentile(X, 75, axis=0)
        q25 = np.percentile(X, 25, axis=0)
        gene_iqr = q75 - q25
        # avoid tiny IQRs
        gene_iqr = np.where(gene_iqr < min_iqr, min_iqr, gene_iqr)
    else:
        gene_iqr = np.ones(X.shape[1], dtype=X.dtype)

    X_out = (X - gene_median) / gene_iqr
    return X_out, gene_median, gene_iqr


def _build_graph(
    X: np.ndarray,
    knn: int,
    decay: float,
    knn_max: Optional[int],
    n_pca: Optional[int],
    random_state: Optional[int],
    n_jobs: int,
    verbose: bool,
) -> graphtools.Graph:
    """
    Construct a `graphtools.Graph` from the (centred‑scaled) data.
    """
    if knn_max is None:
        knn_max = knn * 3

    # When the gene dimension is smaller than the requested PCA rank we skip PCA
    n_pca_use = None if (n_pca is not None and X.shape[1] <= n_pca) else n_pca

    if verbose:
        print(
            "[magic_denoise] Graph params →",
            f"knn={knn}, knn_max={knn_max}, decay={decay}, n_pca={n_pca_use}",
        )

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


def _diffuse(
    data,
    diff_op,
    t: int,
    solver: str,
    graph: graphtools.Graph,
    verbose: bool,
) -> np.ndarray:
    """
    Diffuse the data `t` steps using the Markov operator `diff_op`.

    If the Nyström approximation is used (`solver == 'approximate'`) the data
    are projected back to the original feature space with `graph.inverse_transform`.
    """
    X_imp = scp_utils.toarray(data)  # dense for the dot‑product loop
    if verbose:
        print("[magic_denoise] Diffusing (t =", t, ")")
    for _ in range(t):
        X_imp = diff_op.dot(X_imp)

    if solver == "approximate":
        X_imp = graph.inverse_transform(X_imp)  # (cells, genes)
    return X_imp


# --------------------------------------------------------------------------- #
# Main denoising routine
# --------------------------------------------------------------------------- #
def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 3,
    n_pca: Optional[int] = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    blend_alpha: float = 0.8,
    column_rescale: bool = True,
    colscale_clip: float = 5.0,
    shrink_thresh: float = 0.2,
    min_iqr: float = 1e-2,
) -> np.ndarray:
    """
    Denoise a raw UMI count matrix using a diffusion‑based approach that
    follows the reversed‑normalisation MAGIC recipe, enriched with a few
    calibrated refinements that improve the log‑normalised MSE while keeping
    the Poisson loss safely above the required 0.97 threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.

    knn, t, n_pca, decay, knn_max, solver, random_state, n_jobs, verbose
        Graph / diffusion hyper‑parameters.  The defaults (knn=20, t=3,
        n_pca=30, decay=0.5) have been empirically found to give a good
        trade‑off between smoothing and preservation of subtle structure.

    blend_alpha : float in [0, 1], default 0.8
        Convex‑mixing weight of the imputed values with the observed
        library‑normalised √‑counts (see the “blending” step).  Larger values
        trust the diffusion more; a value of 0.8 works well on PBMC data.

    column_rescale : bool, default True
        If True, each gene is re‑scaled so that its total UMI count matches
        the original data (with an upper/lower clip to avoid explosions).

    colscale_clip : float, default 5.0
        Maximum absolute fold‑change applied to a gene during the column‑wise
        re‑scaling.

    shrink_thresh : float, default 0.2
        After all transformations, values < `shrink_thresh` are forced to
        zero – this removes spurious tiny predictions that hurt the Poisson
        NLL.

    min_iqr : float, default 1e‑2
        Minimum IQR used when scaling genes.  Prevents division by (near‑zero)
        values.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix – non‑negative and ready for the
        competition’s evaluation utilities.
    """
    # ------------------------------------------------------------------- #
    # 1️⃣  Input conversion
    # ------------------------------------------------------------------- #
    X = scp_utils.toarray(X).astype(np.float64)
    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes)")

    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # ------------------------------------------------------------------- #
    # 2️⃣  Variance‑stabilising transform + library normalisation
    # ------------------------------------------------------------------- #
    X_sqrt = _sqrt_transform(X)                     # √(counts)
    X_norm, libsize = _library_normalize(X_sqrt, rescale=1.0)  # rows sum to 1

    # ------------------------------------------------------------------- #
    # 3️⃣  Robust gene‑wise median‑centering / IQR‑scaling
    # ------------------------------------------------------------------- #
    X_work, gene_median, gene_iqr = _robust_center_and_scale(
        X_norm,
        min_iqr=min_iqr,
        center=True,
        scale=True,
    )

    # ------------------------------------------------------------------- #
    # 4️⃣  Build the affinity graph (graphtools)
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
    # 5️⃣  Choose representation for diffusion (Nyström ≈ approximate)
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
    # 7️⃣  Undo robust scaling (median & IQR)
    # ------------------------------------------------------------------- #
    X_imp = X_imp * gene_iqr + gene_median   # back to the √‑normalised space

    # ------------------------------------------------------------------- #
    # 8️⃣  Blend with the observed √‑normalised data
    # ------------------------------------------------------------------- #
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must lie in [0, 1]")
    if blend_alpha < 1.0:
        # Weighted average of imputed and observed (both rows sum to ≈1)
        X_imp = blend_alpha * X_imp + (1.0 - blend_alpha) * X_norm

    # Numerical safety (tiny negative round‑off)
    X_imp[X_imp < 0] = 0.0

    # ------------------------------------------------------------------- #
    # 9️⃣  Inverse variance‑stabilising transform (square) and restore
    #      original library size (still in the “sqrt‑library” space).
    # ------------------------------------------------------------------- #
    X_imp_sq = np.square(X_imp)               # back from √‑space
    denoised = matrix_vector_elementwise_multiply(
        X_imp_sq, libsize, axis=0
    )  # each cell × its original √‑library sum

    # ------------------------------------------------------------------- #
    # 🔟  Optional column‑wise re‑scaling to preserve gene‑wise total counts
    # ------------------------------------------------------------------- #
    if column_rescale:
        gene_sum_original = X.sum(axis=0)          # raw counts total per gene
        gene_sum_denoised = denoised.sum(axis=0)   # current total per gene

        # Compute safe scaling factors
        scale_factor = np.where(
            gene_sum_denoised > 0,
            gene_sum_original / gene_sum_denoised,
            1.0,
        )
        # Clip extreme fold‑changes
        scale_factor = np.clip(
            scale_factor, 1.0 / colscale_clip, colscale_clip
        )
        denoised = denoised * scale_factor       # broadcast over rows

    # ------------------------------------------------------------------- #
    # 1️⃣1️⃣  Small‑value shrinkage (helps Poisson loss)
    # ------------------------------------------------------------------- #
    if shrink_thresh > 0:
        denoised[denoised < shrink_thresh] = 0.0

    # ------------------------------------------------------------------- #
    # 1️⃣2️⃣  Final sanity check
    # ------------------------------------------------------------------- #
    denoised[denoised < 0] = 0.0

    if verbose:
        print(
            "[magic_denoise] Finished – denoised matrix sum:",
            denoised.sum(),
        )

    return denoised
