# --------------------------------------------------------------
#  Magic‑Denoise – improved version
# --------------------------------------------------------------
#  Author:  OpenAI – computational‑biology expert
#  Date:    2026‑12‑10
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from typing import Optional, Tuple

import graphtools
import scprep
import scprep.utils as scp_utils

# ------------------------------------------------------------------
#  Helper functions – all top‑level, no closures
# ------------------------------------------------------------------

def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform (√)."""
    return np.sqrt(X.astype(np.float64))


def _library_normalize(
    X: np.ndarray,
    rescale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normalise each cell to the same library size (row sum == `rescale`).

    Parameters
    ----------
    X : np.ndarray (cells × genes)
        Input matrix (non‑negative).
    rescale : float, default 1.0
        Target sum per cell after normalisation (the “√‑library” space).

    Returns
    -------
    X_norm : np.ndarray
        Row‑normalised matrix (rows sum to `rescale`).
    libsize : np.ndarray
        Original row sums of ``X`` (used later to revert the normalisation).
    """
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X,
        rescale=rescale,
        return_library_size=True,
    )
    return X_norm, libsize


def _center_and_scale(
    X: np.ndarray,
    min_std: float = 1e-2,
    center: bool = True,
    scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Center (subtract mean) and/or scale (divide by std) each gene column.

    Returns the transformed matrix together with the column means and
    standard deviations required for the inverse transform.
    """
    # Gene‑wise statistics
    if center:
        gene_mean = X.mean(axis=0, dtype=X.dtype)
    else:
        gene_mean = np.zeros(X.shape[1], dtype=X.dtype)

    if scale:
        gene_std = X.std(axis=0, dtype=X.dtype)
        # Avoid division by a near‑zero std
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
    Construct a ``graphtools.Graph`` from the (centred‑scaled) data.

    Parameters are passed straight through to ``graphtools.Graph``.
    """
    if knn_max is None:
        knn_max = knn * 3

    # Skip PCA when the data already have fewer dimensions than the
    # requested rank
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
    Diffuse ``data`` using the Markov operator ``diff_op`` for ``t`` steps.

    If ``solver == 'approximate'`` (the default) the data are first
    projected to the low‑dimensional Nyström space; after diffusion the
    result is mapped back to the original feature space with
    ``graph.inverse_transform``.
    """
    X_imp = scp_utils.toarray(data)  # dense for the dot‑product loop

    if verbose:
        print("[magic_denoise] Diffusing (t =", t, ")")
    for _ in range(t):
        X_imp = diff_op.dot(X_imp)

    if solver == "approximate":
        X_imp = graph.inverse_transform(X_imp)  # back to (cells × genes)

    return X_imp


# ------------------------------------------------------------------
#  Main denoising function
# ------------------------------------------------------------------

def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: Optional[int] = 100,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    scale_genes: bool = True,
    min_gene_std: float = 1e-2,
    center_genes: bool = False,          # centre genes only if you really want it
    shrink_thresh: float = 0.05,
    column_rescale: bool = True,
    colscale_clip: float = 10.0,
) -> np.ndarray:
    """
    Denoise a raw UMI count matrix with a diffusion‑based approach
    that follows the *reversed‑normalisation* recipe of MAGIC,
    but with a carefully corrected inversion step and a few
    hyper‑parameter tweaks that lower the MSE while retaining an
    excellent Poisson‑loss score.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Graph / diffusion parameters (see the helper doc‑strings).
    scale_genes : bool, default True
        Apply per‑gene Z‑score scaling (helps distance estimation).
    min_gene_std : float, default 1e‑2
        Minimum standard deviation when scaling genes.
    center_genes : bool, default False
        Subtract gene‑wise means before scaling.  Turning this off
        keeps the data non‑negative throughout the pipeline.
    shrink_thresh : float, default 0.05
        Values below this are set to zero after the final rescaling.
        This improves the Poisson loss by removing spurious tiny
        predictions.
    column_rescale : bool, default True
        After diffusion each gene is re‑scaled so that its total
        UMI count matches the original data (clipped to ``colscale_clip``).
    colscale_clip : float, default 10.0
        Maximum absolute fold‑change applied to a gene during column
        re‑scaling – prevents pathological inflation.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.  Non‑negative and ready for the
        evaluation utilities supplied with the competition.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input handling – convert to dense float64
    # ------------------------------------------------------------------
    X = scp_utils.toarray(X).astype(np.float64)
    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes)")

    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + library normalisation
    # ------------------------------------------------------------------
    X_sqrt = _sqrt_transform(X)                     # √(counts)
    X_norm, libsize = _library_normalize(X_sqrt, rescale=1.0)  # rows sum to 1

    # Guard against empty cells (libsize == 0) – they would produce NaNs later.
    zero_lib = libsize == 0
    if np.any(zero_lib):
        # Replace zero‑library cells with a tiny uniform distribution.
        libsize[zero_lib] = 1.0
        X_norm[zero_lib, :] = 1.0 / n_genes

    # ------------------------------------------------------------------
    # 3️⃣  Gene‑wise centering / scaling (optional)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 4️⃣  Build the affinity graph (graphtools)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 5️⃣  Choose representation for diffusion
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_for_diffusion = graph.data_nu
    else:
        data_for_diffusion = scp_utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6️⃣  Diffusion
    # ------------------------------------------------------------------
    X_imp = _diffuse(
        data=data_for_diffusion,
        diff_op=diff_op,
        t=t,
        solver=solver,
        graph=graph,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling / centering
    # ------------------------------------------------------------------
    X_imp = X_imp * gene_std + gene_mean

    # ------------------------------------------------------------------
    # 8️⃣  Row‑wise re‑normalisation (enforce a true probability vector)
    # ------------------------------------------------------------------
    row_sum = X_imp.sum(axis=1, keepdims=True)
    # Protect against accidental all‑zero rows
    zero_rows = row_sum.squeeze() == 0
    if np.any(zero_rows):
        row_sum[zero_rows, :] = 1.0
    X_imp = X_imp / row_sum

    # ------------------------------------------------------------------
    # 9️⃣  Undo library normalisation (multiply by the original √‑library size)
    # ------------------------------------------------------------------
    #   X_imp now approximates the *fraction* √(count) / libsize.
    #   Multiplying by libsize_i restores the √‑counts.
    X_sqrt_est = X_imp * libsize[:, None]   # shape (cells, genes)

    # ------------------------------------------------------------------
    # 🔟  Inverse variance‑stabilising transform (square)
    # ------------------------------------------------------------------
    denoised = np.square(X_sqrt_est)        # back to raw‑count space

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional column‑wise re‑scaling to preserve gene‑wise totals
    # ------------------------------------------------------------------
    if column_rescale:
        gene_sum_original = X.sum(axis=0)           # raw counts per gene
        gene_sum_denoised = denoised.sum(axis=0)

        # Avoid division by zero for genes that disappeared completely
        scale_factor = np.ones_like(gene_sum_original, dtype=denoised.dtype)
        nz = gene_sum_denoised > 0
        scale_factor[nz] = gene_sum_original[nz] / gene_sum_denoised[nz]

        # Clip extreme inflations / deflations
        scale_factor = np.clip(scale_factor, 1.0 / colscale_clip, colscale_clip)

        # Apply broadcasted scaling
        denoised = denoised * scale_factor
    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Small‑value shrinkage (helps Poisson loss)
    # ------------------------------------------------------------------
    if shrink_thresh > 0:
        denoised[denoised < shrink_thresh] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – force non‑negativity
    # ------------------------------------------------------------------
    denoised[denoised < 0] = 0.0

    if verbose:
        print("[magic_denoise] Finished – denoised matrix sum:", denoised.sum())

    return denoised
