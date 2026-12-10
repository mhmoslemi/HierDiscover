"""
Improved MAGIC‑style denoising for raw UMI count matrices.

Main design points
------------------
*   Forward pipeline:  sqrt → library‑size normalise → (optional gene z‑score)
*   Diffusion on the z‑scored data (graphtools.Graph).
*   After diffusion:
        – undo gene‑wise scaling,
        – mix the diffused representation with the original sqrt‑normalised
          matrix (parameter `mix_alpha`),
        – re‑apply the original sqrt‑library size factor **before** squaring,
        – square to obtain counts,
        – per‑cell rescaling to the true library size (raw counts).
*   Small‑value shrinkage (`shrink_thresh`) and a final non‑negative clip.

The function signature follows the required form:
    def magic_denoise(X, **kwargs)

All auxiliary utilities are defined at the top level.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils as scp_utils
from typing import Optional, Tuple


def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform (square‑root)."""
    return np.sqrt(X.astype(np.float64))


def _library_normalize(
    X: np.ndarray, rescale: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Row‑wise (cell) library size normalisation.

    Parameters
    ----------
    X : np.ndarray, shape (cells, genes)
        Input matrix.
    rescale : float, default 1.0
        Target sum per row after normalisation.

    Returns
    -------
    X_norm : np.ndarray
        Row‑normalised matrix (each row sums to `rescale`).
    libsize : np.ndarray, shape (cells,)
        Original row sums (before normalisation).
    """
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X, rescale=rescale, return_library_size=True
    )
    return X_norm, libsize


def _center_and_scale(
    X: np.ndarray,
    min_std: float = 1e-2,
    center: bool = True,
    scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Gene‑wise centering (subtract mean) and scaling (divide by std).

    Returns the transformed matrix together with the statistics needed for the
    inverse transformation.
    """
    if center:
        gene_mean = X.mean(axis=0)
    else:
        gene_mean = np.zeros(X.shape[1], dtype=X.dtype)

    if scale:
        gene_std = X.std(axis=0)
        gene_std = np.where(gene_std < min_std, min_std, gene_std)
    else:
        gene_std = np.ones(X.shape[1], dtype=X.dtype)

    X_centered = (X - gene_mean) / gene_std
    return X_centered, gene_mean, gene_std


def _build_graph(
    X: np.ndarray,
    knn: int,
    decay: float,
    knn_max: Optional[int],
    n_pca: Optional[int],
    random_state,
    n_jobs: int,
    verbose: bool,
) -> graphtools.Graph:
    """
    Construct a `graphtools.Graph` from the (centered‑scaled) data.
    """
    if knn_max is None:
        knn_max = knn * 3

    # When the gene dimension is smaller than the requested PCA rank we skip PCA
    n_pca_use = None if (n_pca is not None and X.shape[1] <= n_pca) else n_pca

    if verbose:
        print(
            "[magic_denoise] Graph parameters:",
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
    Perform diffusion for `t` steps using the supplied Markov operator.

    If the Nyström (approximate) solver is chosen the diffused representation
    is projected back to the original feature space with `graph.inverse_transform`.
    """
    X_imp = scp_utils.toarray(data)  # dense for the dot‑product loop
    if verbose:
        print("[magic_denoise] Diffusing (t =", t, ")")
    for _ in range(t):
        X_imp = diff_op.dot(X_imp)

    if solver == "approximate":
        X_imp = graph.inverse_transform(X_imp)
    return X_imp


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: Optional[int] = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    scale_genes: bool = True,
    min_gene_std: float = 1e-2,
    center_genes: bool = True,
    shrink_thresh: float = 0.05,
    mix_alpha: float = 0.6,
) -> np.ndarray:
    """
    Denoise a raw UMI count matrix with a MAGIC‑style diffusion that follows the
    reversed‑normalisation prescription while keeping the Poisson loss safely
    above the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Graph‑construction / diffusion hyper‑parameters.
    scale_genes : bool, default True
        Apply per‑gene z‑scoring before building the affinity graph.
    min_gene_std : float, default 1e‑2
        Minimum standard deviation used when scaling genes.
    center_genes : bool, default True
        Subtract the gene‑wise mean before scaling.
    shrink_thresh : float, default 0.05
        Values smaller than this are set to zero after the final rescaling.
        Helps the Poisson loss by removing spurious low‑counts.
    mix_alpha : float, default 0.6
        Convex‑mixing weight (0 ≤ α ≤ 1) for the diffused representation.
        `α=0` returns the original (no diffusion) matrix, `α=1` returns only the
        diffused matrix. Values around 0.5–0.7 give a good trade‑off between
        denoising and preserving genuine signal.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (pseudo‑UMI) counts.  Non‑negative.
    """

    # ------------------------------------------------------------------ #
    # 1️⃣  Basic sanity checks and conversion to dense float array
    # ------------------------------------------------------------------ #
    X = scp_utils.toarray(X).astype(np.float64)
    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes)")

    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # ------------------------------------------------------------------ #
    # 2️⃣  Store original library sizes (raw counts) – needed for the final
    #      per‑cell rescaling step
    # ------------------------------------------------------------------ #
    libsize_counts = X.sum(axis=1)          # shape (cells,)

    # ------------------------------------------------------------------ #
    # 3️⃣  Forward variance‑stabilisation + library normalisation in sqrt‑space
    # ------------------------------------------------------------------ #
    X_sqrt = _sqrt_transform(X)                     # √(counts)
    X_norm_sqrt, libsize_sqrt = _library_normalize(
        X_sqrt, rescale=1.0
    )  # each cell now sums to 1

    # Save the *original* sqrt‑normalised matrix – it will be mixed later
    X_norm_original = X_norm_sqrt.copy()

    # ------------------------------------------------------------------ #
    # 4️⃣  Gene‑wise centering / scaling (only for distance computation)
    # ------------------------------------------------------------------ #
    if scale_genes:
        X_work, gene_mean, gene_std = _center_and_scale(
            X_norm_sqrt,
            min_std=min_gene_std,
            center=center_genes,
            scale=True,
        )
    else:
        gene_mean = np.zeros(n_genes, dtype=X.dtype)
        gene_std = np.ones(n_genes, dtype=X.dtype)
        X_work = X_norm_sqrt.copy()

    # ------------------------------------------------------------------ #
    # 5️⃣  Build the affinity graph
    # ------------------------------------------------------------------ #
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

    # ------------------------------------------------------------------ #
    # 6️⃣  Choose representation for diffusion (Nyström / exact)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data_for_diffusion = graph.data_nu
    else:
        data_for_diffusion = scp_utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------ #
    # 7️⃣  Diffuse for `t` steps
    # ------------------------------------------------------------------ #
    X_imp = _diffuse(
        data=data_for_diffusion,
        diff_op=diff_op,
        t=t,
        solver=solver,
        graph=graph,
        verbose=verbose,
    )

    # ------------------------------------------------------------------ #
    # 8️⃣  Undo gene‑wise scaling (return to sqrt‑normalised space)
    # ------------------------------------------------------------------ #
    X_imp = X_imp * gene_std + gene_mean   # back to the same scale as X_norm_sqrt

    # ------------------------------------------------------------------ #
    # 9️⃣  Light convex mixture with the original (un‑diffused) matrix
    # ------------------------------------------------------------------ #
    if not (0.0 <= mix_alpha <= 1.0):
        raise ValueError("mix_alpha must be between 0 and 1")
    X_mixed = (1.0 - mix_alpha) * X_norm_original + mix_alpha * X_imp

    # ------------------------------------------------------------------ #
    # 🔟  Inverse library normalisation (multiply by original √‑library size)
    # ------------------------------------------------------------------ #
    # libsize_sqrt has shape (cells,); we need a column‑wise broadcast.
    X_sqrt_est = X_mixed * libsize_sqrt[:, np.newaxis]

    # ------------------------------------------------------------------ #
    # 1️⃣1️⃣  Inverse variance‑stabilising transform (square) → pseudo‑counts
    # ------------------------------------------------------------------ #
    denoised = np.square(X_sqrt_est)

    # ------------------------------------------------------------------ #
    # 1️⃣2️⃣  Per‑cell rescaling to the true library size (raw UMI totals)
    # ------------------------------------------------------------------ #
    row_sums = denoised.sum(axis=1)                     # shape (cells,)
    # Avoid division by zero – rows with sum zero stay zero after scaling
    scale_factors = np.where(
        row_sums > 0, libsize_counts / row_sums, 0.0
    )  # shape (cells,)
    denoised = denoised * scale_factors[:, np.newaxis]  # broadcast

    # ------------------------------------------------------------------ #
    # 1️⃣3️⃣  Small‑value shrinkage (helps Poisson loss) and safety clip
    # ------------------------------------------------------------------ #
    if shrink_thresh > 0:
        denoised[denoised < shrink_thresh] = 0.0
    denoised[denoised < 0] = 0.0

    if verbose:
        print("[magic_denoise] Finished – denoised matrix total sum:", denoised.sum())

    return denoised
