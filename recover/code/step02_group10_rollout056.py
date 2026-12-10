"""
magic_denoise – a fast, pure‑Python diffusion based imputer for scRNA‑seq counts.

Key ideas
---------
*  Use the Anscombe variance‑stabilising transform (2·√(x+3/8)).
*  Normalise cell libraries **after** the VST (reversed normalisation).
*  Build a graph with graphtools (cosine distance, moderate k‑NN, PCA).
*  Diffuse the (scaled) data with a short diffusion (t≈3) – the magic number.
*  Undo all normalisations, optionally re‑scale genes, and prune tiny values.

The routine returns a dense ``np.ndarray`` of the same shape as the input.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils as scp_utils
import scanpy as sc
from typing import Optional, Tuple


# --------------------------------------------------------------------------- #
# 1.  Transformations
# --------------------------------------------------------------------------- #
def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe VST:  f(x) = 2·sqrt(x + 3/8)."""
    return 2.0 * np.sqrt(X.astype(np.float64) + 3.0 / 8.0)


def _inverse_anscombe_transform(Y: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe VST:  x = (y/2)^2 – 3/8 (clipped at 0)."""
    X = (Y / 2.0) ** 2 - 3.0 / 8.0
    # numerical issues can produce tiny negatives → clamp
    return np.where(X < 0, 0.0, X)


def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Legacy simple √ transform – kept for backward compatibility."""
    return np.sqrt(X.astype(np.float64))


def _inverse_sqrt_transform(Y: np.ndarray) -> np.ndarray:
    """Inverse of the simple √ VST (i.e. y²)."""
    return np.square(Y)


# --------------------------------------------------------------------------- #
# 2.  Normalisation helpers
# --------------------------------------------------------------------------- #
def _library_normalize(
    X: np.ndarray,
    rescale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normalise each cell to the same library size (row‑sum == ``rescale``).

    Returns
    -------
    X_norm : np.ndarray (cells × genes)
        Row‑normalised matrix.
    libsize : np.ndarray (cells,)
        Original library sizes (row sums of the *un*normalised input).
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

    Returns
    -------
    X_centered : np.ndarray
    gene_mean   : np.ndarray
    gene_std    : np.ndarray
    """
    gene_mean = X.mean(axis=0) if center else np.zeros(X.shape[1], dtype=X.dtype)
    gene_std = X.std(axis=0) if scale else np.ones(X.shape[1], dtype=X.dtype)

    # avoid division by (near) zero
    gene_std = np.where(gene_std < min_std, min_std, gene_std)

    X_centered = (X - gene_mean) / gene_std
    return X_centered, gene_mean, gene_std


# --------------------------------------------------------------------------- #
# 3.  Graph construction
# --------------------------------------------------------------------------- #
def _build_graph(
    X: np.ndarray,
    knn: int,
    decay: float,
    knn_max: Optional[int],
    n_pca: Optional[int],
    random_state,
    n_jobs: int,
    metric: str,
    verbose: bool,
) -> graphtools.Graph:
    """
    Construct a ``graphtools.Graph`` from the (centred‑scaled) data.
    """
    if knn_max is None:
        knn_max = knn * 3

    # If the gene dimension is smaller than the requested PCA rank we skip PCA
    n_pca_use = None if (n_pca is not None and X.shape[1] <= n_pca) else n_pca

    if verbose:
        print(
            "[magic_denoise] Graph construction – knn:",
            knn,
            "knn_max:",
            knn_max,
            "decay:",
            decay,
            "n_pca:",
            n_pca_use,
            "metric:",
            metric,
        )

    graph = graphtools.Graph(
        X,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


# --------------------------------------------------------------------------- #
# 4.  Diffusion routine
# --------------------------------------------------------------------------- #
def _diffuse(
    data,
    diff_op,
    t: int,
    solver: str,
    graph: graphtools.Graph,
    verbose: bool,
) -> np.ndarray:
    """
    Diffuse the data ``t`` steps with the Markov operator ``diff_op``.
    When the Nyström approximation is used (``solver == "approximate"``)
    the data are projected back to the original feature space using
    ``graph.inverse_transform``.
    """
    # Ensure dense representation for the matrix‑vector product loop
    X_imp = scp_utils.toarray(data)
    if verbose:
        print("[magic_denoise] Diffusing – t =", t, "steps")

    for _ in range(t):
        X_imp = diff_op.dot(X_imp)

    if solver == "approximate":
        X_imp = graph.inverse_transform(X_imp)  # back to gene space
    return X_imp


# --------------------------------------------------------------------------- #
# 5.  Main denoising function
# --------------------------------------------------------------------------- #
def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: Optional[int] = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    scale_genes: bool = True,
    min_gene_std: float = 1e-2,
    center_genes: bool = True,
    shrink_thresh: float = 0.08,
    column_rescale: bool = True,
    colscale_clip: float = 5.0,
    use_anscombe: bool = True,
    metric: str = "cosine",
) -> np.ndarray:
    """
    Denoise a raw UMI count matrix using a diffusion‑based approach that
    follows the “reversed‑normalisation” recipe of MAGIC, but with several
    lightweight refinements (Anscombe VST, larger PCA, cosine metric, tighter
    column rescaling, and aggressive tiny‑value shrinkage).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, metric
        Graph / diffusion parameters.
    scale_genes, min_gene_std, center_genes
        Whether to z‑score genes before building the graph.
    shrink_thresh
        Values smaller than this are set to zero after the final rescaling.
        Helps the Poisson loss by removing spurious low‑counts.
    column_rescale
        After diffusion each gene is multiplied by a factor that makes its
        total UMI count match the original data (clipped to ``colscale_clip``).
    colscale_clip
        Maximum absolute fold‑change applied to a gene during column
        re‑scaling. Prevents extreme inflation that could hurt the Poisson loss.
    use_anscombe
        If True (default) use the Anscombe VST; otherwise fall back to the
        simple √ transform.
    verbose
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix – non‑negative and ready for evaluation.
    """
    # --------------------------------------------------------------------- #
    # 0️⃣  Basic sanity checks & conversion to dense float array
    # --------------------------------------------------------------------- #
    X = scp_utils.toarray(X).astype(np.float64)
    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes)")

    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # --------------------------------------------------------------------- #
    # 1️⃣  Variance‑stabilising transform (Anscombe or √)
    # --------------------------------------------------------------------- #
    if use_anscombe:
        X_vst = _anscombe_transform(X)
    else:
        X_vst = _sqrt_transform(X)

    # --------------------------------------------------------------------- #
    # 2️⃣  Library normalisation in the VST‑space (reversed normalisation)
    # --------------------------------------------------------------------- #
    X_norm, libsize = _library_normalize(X_vst, rescale=1.0)  # each row → sum 1

    # --------------------------------------------------------------------- #
    # 3️⃣  Optional gene‑wise centering / scaling (z‑score)
    # --------------------------------------------------------------------- #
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

    # --------------------------------------------------------------------- #
    # 4️⃣  Build the affinity graph (graphtools)
    # --------------------------------------------------------------------- #
    graph = _build_graph(
        X_work,
        knn=knn,
        decay=decay,
        knn_max=knn_max,
        n_pca=n_pca,
        random_state=random_state,
        n_jobs=n_jobs,
        metric=metric,
        verbose=verbose,
    )
    diff_op = graph.diff_op

    # --------------------------------------------------------------------- #
    # 5️⃣  Choose representation for diffusion (Nyström approximation)
    # --------------------------------------------------------------------- #
    if solver == "approximate":
        data_for_diffusion = graph.data_nu
    else:
        # exact – use the (possibly PCA‑reduced) data stored in the graph
        data_for_diffusion = scp_utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------------- #
    # 6️⃣  Diffusion
    # --------------------------------------------------------------------- #
    X_imp = _diffuse(
        data=data_for_diffusion,
        diff_op=diff_op,
        t=t,
        solver=solver,
        graph=graph,
        verbose=verbose,
    )

    # --------------------------------------------------------------------- #
    # 7️⃣  Undo gene‑wise scaling / centering
    # --------------------------------------------------------------------- #
    X_imp = X_imp * gene_std + gene_mean

    # --------------------------------------------------------------------- #
    # 8️⃣  Inverse VST **and** restore original library size
    # --------------------------------------------------------------------- #
    if use_anscombe:
        # Inverse Anscombe first, then multiply by the original lib‑size
        X_imp = _inverse_anscombe_transform(X_imp)
    else:
        X_imp = _inverse_sqrt_transform(X_imp)

    # Multiply each cell by the original (VST‑space) library size.
    # ``matrix_vector_elementwise_multiply`` is just a fast row‑wise scaling.
    denoised = scp_utils.matrix_vector_elementwise_multiply(
        X_imp, libsize, axis=0
    )  # shape (cells, genes)

    # --------------------------------------------------------------------- #
    # 9️⃣  Optional column‑wise re‑scaling to preserve gene‑wise total counts
    # --------------------------------------------------------------------- #
    if column_rescale:
        gene_sum_original = X.sum(axis=0)          # raw counts per gene
        gene_sum_denoised = denoised.sum(axis=0)   # after diffusion

        # avoid division by zero – keep factor = 1 for genes that vanished
        scale_factor = np.where(
            gene_sum_denoised > 0,
            gene_sum_original / gene_sum_denoised,
            1.0,
        )
        # Clip extreme fold‑changes (protect Poisson loss)
        scale_factor = np.clip(
            scale_factor,
            1.0 / colscale_clip,
            colscale_clip,
        )
        denoised = denoised * scale_factor  # broadcast over rows

    # --------------------------------------------------------------------- #
    # 1️⃣0️⃣  Small‑value shrinkage (helps Poisson loss)
    # --------------------------------------------------------------------- #
    if shrink_thresh > 0:
        denoised[denoised < shrink_thresh] = 0.0

    # --------------------------------------------------------------------- #
    # 1️⃣1️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------------- #
    denoised[denoised < 0] = 0.0

    if verbose:
        print("[magic_denoise] Finished – denoised matrix sum:", denoised.sum())

    return denoised
