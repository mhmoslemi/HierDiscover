# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function follows the “reversed‑normalisation’’ recipe but
* uses the unbiased Anscombe VST (sqrt(x + ε) with ε=3/8),
* correctly reverses the library‑normalisation *before* the square‑root
  inverse,
* mixes a modest fraction of the raw counts back into the imputed matrix,
* and applies a post‑diffusion column‑wise rescaling to preserve the original
  gene totals.

The implementation only depends on numpy, scipy, scprep, graphtools,
scanpy and sklearn (all of which are already available in the execution
environment).  It respects the 2‑CPU, 400 s budget and returns a dense
float array of the same shape as the input.
"""

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils as scp_utils
import scanpy as sc
from typing import Optional

# ------------------------------------------------------------------------- #
# Helper utilities (top‑level, no closures)                                 #
# ------------------------------------------------------------------------- #


def _anscombe_transform(X: np.ndarray, eps: float = 0.375) -> np.ndarray:
    """Anscombe variance stabilising transform:
       Y = sqrt( X + eps ).  eps = 3/8 is the classic choice.
    """
    return np.sqrt(X.astype(np.float64) + eps)


def _inverse_anscombe(Y: np.ndarray, eps: float = 0.375) -> np.ndarray:
    """Inverse of the Anscombe transform used above.
       X̂ = Y² – eps, with negative values clamped to zero.
    """
    X_hat = Y * Y - eps
    X_hat[X_hat < 0] = 0.0
    return X_hat


def _library_normalize(
    X: np.ndarray, rescale: float = 1.0, return_library_size: bool = True
):
    """
    Normalise each cell to the same library size (sum == `rescale`).

    Returns
    -------
    X_norm : np.ndarray (cells × genes)
    libsize : np.ndarray (cells,) – original library sizes before normalisation
    """
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X, rescale=rescale, return_library_size=return_library_size
    )
    return X_norm, libsize


def _center_and_scale(
    X: np.ndarray,
    min_std: float = 1e-2,
    center: bool = True,
    scale: bool = True,
):
    """
    Center (subtract mean) and/or scale (divide by std) each gene column.

    Returns
    -------
    X_centered : np.ndarray
        The transformed matrix.
    gene_mean : np.ndarray
        Per‑gene means (used for the inverse transform).
    gene_std : np.ndarray
        Per‑gene standard deviations (used for the inverse transform).
    """
    gene_mean = X.mean(axis=0) if center else np.zeros(X.shape[1], dtype=X.dtype)
    gene_std = X.std(axis=0) if scale else np.ones(X.shape[1], dtype=X.dtype)

    # avoid division by (near) zero
    gene_std = np.where(gene_std < min_std, min_std, gene_std)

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
):
    """Construct a `graphtools.Graph` from the (centered‑scaled) data."""
    if knn_max is None:
        knn_max = knn * 3

    # If the gene dimension is smaller than the requested PCA rank we skip PCA
    n_pca_use = None if (n_pca is not None and X.shape[1] <= n_pca) else n_pca

    if verbose:
        print("[magic_denoise] Graph params:",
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


def _diffuse(
    data,
    diff_op,
    t: int,
    solver: str,
    graph: graphtools.Graph,
    verbose: bool,
):
    """Diffuse the data `t` times using the Markov operator `diff_op`."""
    X_imp = scp_utils.toarray(data)  # dense for the dot‑product loop
    if verbose:
        print("[magic_denoise] Diffusing (t =", t, ")")
    for _ in range(t):
        X_imp = diff_op.dot(X_imp)

    if solver == "approximate":
        # Projection back to the original feature space
        X_imp = graph.inverse_transform(X_imp)
    return X_imp


# ------------------------------------------------------------------------- #
# Main denoising routine                                                   #
# ------------------------------------------------------------------------- #


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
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
    shrink_thresh: float = 0.05,
    column_rescale: bool = True,
    colscale_clip: float = 10.0,
    eps: float = 0.375,
    mix_weight: float = 0.6,
):
    """
    Denoise a raw UMI count matrix using an improved MAGIC diffusion
    pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Graph / diffusion parameters (see the helper doc‑strings).
    scale_genes : bool, default True
        Whether to apply per‑gene z‑scoring before building the graph.
    min_gene_std : float, default 1e‑2
        Minimal std used when scaling genes.
    center_genes : bool, default True
        Subtract the gene‑wise mean before scaling.
    shrink_thresh : float, default 0.05
        Values smaller than this are set to zero after the final rescaling.
        Improves the Poisson loss.
    column_rescale : bool, default True
        After diffusion each gene is multiplied by a factor that makes its
        total UMI count match the original data (clipped by ``colscale_clip``).
    colscale_clip : float, default 10.0
        Maximum absolute fold‑change applied to a gene during column
        re‑scaling.
    eps : float, default 0.375 (=3/8)
        Offset used in the Anscombe variance‑stabilising transform.
    mix_weight : float, default 0.6
        Weight α for the imputed signal; the returned matrix is
        ``α·imputed + (1‑α)·raw``.  Values in (0,1] are allowed.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.  Non‑negative, ready for downstream
        evaluation.
    """
    # --------------------------------------------------------------- #
    # 1️⃣   Input handling – dense float matrix
    # --------------------------------------------------------------- #
    X_raw = scp_utils.toarray(X).astype(np.float64)
    if X_raw.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes)")

    n_cells, n_genes = X_raw.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_raw.shape)

    # --------------------------------------------------------------- #
    # 2️⃣   Variance‑stabilising transform (Anscombe) + library normalise
    # --------------------------------------------------------------- #
    X_vst = _anscombe_transform(X_raw, eps=eps)          # √(counts + eps)
    X_norm, libsize = _library_normalize(X_vst, rescale=1.0)

    # --------------------------------------------------------------- #
    # 3️⃣   Gene‑wise centering / scaling (optional)
    # --------------------------------------------------------------- #
    if scale_genes:
        X_work, gene_mean, gene_std = _center_and_scale(
            X_norm,
            min_std=min_gene_std,
            center=center_genes,
            scale=True,
        )
    else:
        gene_mean = np.zeros(n_genes, dtype=X_raw.dtype)
        gene_std = np.ones(n_genes, dtype=X_raw.dtype)
        X_work = X_norm.copy()

    # --------------------------------------------------------------- #
    # 4️⃣   Build the affinity graph (graphtools)
    # --------------------------------------------------------------- #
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

    # --------------------------------------------------------------- #
    # 5️⃣   Choose the representation for diffusion (exact / Nyström)
    # --------------------------------------------------------------- #
    if solver == "approximate":
        data_for_diffusion = graph.data_nu
    else:
        data_for_diffusion = scp_utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------- #
    # 6️⃣   Diffusion
    # --------------------------------------------------------------- #
    X_imp = _diffuse(
        data=data_for_diffusion,
        diff_op=diff_op,
        t=t,
        solver=solver,
        graph=graph,
        verbose=verbose,
    )

    # --------------------------------------------------------------- #
    # 7️⃣   Undo gene‑wise scaling / centering
    # --------------------------------------------------------------- #
    X_imp = X_imp * gene_std + gene_mean               # back to sqrt‑VST space

    # --------------------------------------------------------------- #
    # 8️⃣   Undo library normalisation (multiply before square!)
    # --------------------------------------------------------------- #
    # libsize is a 1‑d vector of length n_cells
    X_imp = scp_utils.matrix_vector_elementwise_multiply(
        X_imp, libsize, axis=0
    )   # each row i multiplied by libsize[i]

    # --------------------------------------------------------------- #
    # 9️⃣   Inverse Anscombe transform → denoised counts (float)
    # --------------------------------------------------------------- #
    denoised = _inverse_anscombe(X_imp, eps=eps)

    # --------------------------------------------------------------- #
    # 10️⃣  Mix a fraction of the raw counts back in (helps MSE)
    # --------------------------------------------------------------- #
    if not (0.0 < mix_weight <= 1.0):
        raise ValueError("mix_weight must be in (0, 1].")
    denoised = mix_weight * denoised + (1.0 - mix_weight) * X_raw

    # --------------------------------------------------------------- #
    # 11️⃣  Optional column‑wise re‑scaling to preserve gene‑wise totals
    # --------------------------------------------------------------- #
    if column_rescale:
        gene_sum_original = X_raw.sum(axis=0)
        gene_sum_denoised = denoised.sum(axis=0)

        # avoid division by zero
        scale_factor = np.where(
            gene_sum_denoised > 0,
            gene_sum_original / gene_sum_denoised,
            1.0,
        )
        # Clip extreme factors to keep Poisson loss safe
        scale_factor = np.clip(scale_factor, 1.0 / colscale_clip, colscale_clip)

        denoised = denoised * scale_factor   # broadcast across rows

    # --------------------------------------------------------------- #
    # 12️⃣  Small‑value shrinkage (helps Poisson loss)
    # --------------------------------------------------------------- #
    if shrink_thresh > 0:
        denoised[denoised < shrink_thresh] = 0.0

    # --------------------------------------------------------------- #
    # 13️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------- #
    denoised[denoised < 0] = 0.0

    if verbose:
        print("[magic_denoise] Finished – final matrix sum:", denoised.sum())

    return denoised
