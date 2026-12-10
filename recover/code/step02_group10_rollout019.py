# -*- coding: utf-8 -*-
"""
magic_denoise – an improved diffusion‑based denoiser for scRNA‑seq UMI counts.

The function follows the “reversed‑normalisation” recipe of MAGIC but
adds a proper Anscombe variance‑stabilising transform and correct inverse
scaling.  It returns a dense float matrix of the same shape as the input
raw count matrix.
"""

from typing import Optional, Any

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils as scp_utils

# ----------------------------------------------------------------------
# Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _vst_transform(X: np.ndarray, method: str = "anscombe") -> np.ndarray:
    """
    Variance‑stabilising transform for count data.

    Parameters
    ----------
    X : np.ndarray
        Raw integer UMI counts (non‑negative).
    method : {"sqrt", "anscombe"}
        Which transform to use.
        * ``sqrt`` – plain square‑root (default in original MAGIC).
        * ``anscombe`` – 2·√(x+3/8), the classic Anscombe VST for Poisson data.

    Returns
    -------
    np.ndarray
        Transformed matrix (float64).
    """
    X = X.astype(np.float64)
    if method == "sqrt":
        return np.sqrt(X)
    if method == "anscombe":
        return 2.0 * np.sqrt(X + 3.0 / 8.0)
    raise ValueError(f"Unsupported VST method: {method!r}")


def _vst_inverse(Y: np.ndarray, method: str = "anscombe") -> np.ndarray:
    """
    Inverse of the variance‑stabilising transform.

    Parameters
    ----------
    Y : np.ndarray
        Matrix that has been transformed with :func:`_vst_transform`.
    method : {"sqrt", "anscombe"}
        Must match the forward transform.

    Returns
    -------
    np.ndarray
        Approximation of the original count matrix (non‑negative).
    """
    if method == "sqrt":
        X = np.square(Y)
    elif method == "anscombe":
        # ((y/2)^2) - 3/8 ; clip to zero because the analytic inverse can be slightly negative
        X = (Y / 2.0) ** 2 - 3.0 / 8.0
        X = np.where(X < 0, 0.0, X)
    else:
        raise ValueError(f"Unsupported VST method: {method!r}")
    return X


def _library_normalize(
    X: np.ndarray, rescale: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Normalise each cell to the same library size (row sum == ``rescale``).

    Returns
    -------
    X_norm : np.ndarray (cells × genes)
        Normalised matrix.
    libsize : np.ndarray (cells,)
        Original library sizes (row sums) before normalisation.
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Center (subtract mean) and/or scale (divide by std) each gene column.

    Returns the transformed matrix together with the means and stds
    that are required for the inverse transformation.
    """
    if center:
        gene_mean = X.mean(axis=0)
    else:
        gene_mean = np.zeros(X.shape[1], dtype=X.dtype)

    if scale:
        gene_std = X.std(axis=0)
        # avoid division by (near) zero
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
    random_state: Optional[int],
    n_jobs: int,
    verbose: bool,
) -> graphtools.Graph:
    """
    Construct a ``graphtools.Graph`` from the (centred‑scaled) data.
    """
    if knn_max is None:
        knn_max = knn * 3

    # Do PCA only if requested and the gene dimension is larger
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
) -> np.ndarray:
    """
    Diffuse the data ``t`` times using the Markov operator ``diff_op``.

    If the Nyström approximation is used (``solver == "approximate"``) the data
    are projected back to the original feature space with ``graph.inverse_transform``.
    """
    X_imp = scp_utils.toarray(data)  # dense for the dot‑product loop
    if verbose:
        print("[magic_denoise] Diffusing for t =", t)

    for _ in range(t):
        X_imp = diff_op.dot(X_imp)

    if solver == "approximate":
        # Transform back from the Nyström basis to the original gene space
        X_imp = graph.inverse_transform(X_imp)

    return X_imp


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------


def magic_denoise(X, **kwargs) -> np.ndarray:
    """
    Denoise a raw UMI count matrix using a diffusion‑based approach that
    builds on MAGIC while applying a proper Anscombe VST and correct
    inverse scaling.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.

    **kwargs
        Optional hyper‑parameters.  The most useful are listed below;
        any not supplied are taken from the defaults.

        - knn: int (default 15) – number of nearest neighbours for the graph.
        - t: int (default 3) – number of diffusion steps.
        - n_pca: int or None (default 30) – dimensionality of the PCA
          used internally by `graphtools`.
        - solver: {"approximate", "exact"} (default "approximate") – diffusion solver.
        - decay: float (default 1.0) – diffusion kernel decay factor.
        - knn_max: int or None (default None) – max candidates examined per cell.
        - random_state: int or None (default None) – reproducibility seed.
        - n_jobs: int (default 2) – parallel threads for graph construction.
        - verbose: bool (default False) – print progress information.
        - scale_genes: bool (default True) – whether to z‑score genes before diffusion.
        - min_gene_std: float (default 1e-2) – floor for gene‑wise std dev.
        - center_genes: bool (default True) – subtract gene mean before scaling.
        - shrink_thresh: float (default 0.25) – values below this are set to zero.
        - column_rescale: bool (default False) – preserve gene‑wise totals (optional).
        - colscale_clip: float (default 10.0) – clipping for column rescaling.
        - vst: {"sqrt", "anscombe"} (default "anscombe") – variance‑stabilising transform.
        - budget_s: float or None – maximum wall‑clock seconds (unused but accepted).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.  All entries are non‑negative.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Parse hyper‑parameters
    # ------------------------------------------------------------------
    knn = kwargs.get("knn", 15)
    t = kwargs.get("t", 3)
    n_pca = kwargs.get("n_pca", 30)
    solver = kwargs.get("solver", "approximate")
    decay = kwargs.get("decay", 1.0)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 2)
    verbose = kwargs.get("verbose", False)

    scale_genes = kwargs.get("scale_genes", True)
    min_gene_std = kwargs.get("min_gene_std", 1e-2)
    center_genes = kwargs.get("center_genes", True)

    shrink_thresh = kwargs.get("shrink_thresh", 0.25)
    column_rescale = kwargs.get("column_rescale", False)
    colscale_clip = kwargs.get("colscale_clip", 10.0)

    vst = kwargs.get("vst", "anscombe")
    # budget_s is accepted for API compatibility but not needed here
    # budget_s = kwargs.get("budget_s", None)

    # ------------------------------------------------------------------
    # 2️⃣  Convert to dense float matrix
    # ------------------------------------------------------------------
    X = scp_utils.toarray(X).astype(np.float64)
    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes)")

    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # ------------------------------------------------------------------
    # 3️⃣  Variance‑stabilising transform (Anscombe or sqrt)
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X, method=vst)          # shape (cells, genes)

    # ------------------------------------------------------------------
    # 4️⃣  Library‑size normalisation in the VST space
    # ------------------------------------------------------------------
    X_norm, libsize = _library_normalize(X_vst, rescale=1.0)   # rows sum to 1

    # ------------------------------------------------------------------
    # 5️⃣  Optional per‑gene centering / scaling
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
    # 6️⃣  Build the affinity graph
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
    # 7️⃣  Choose representation for diffusion
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_for_diffusion = graph.data_nu          # Nyström landmarks
    else:
        # exact diffusion on the (possibly PCA‑reduced) full data matrix
        data_for_diffusion = scp_utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 8️⃣  Diffuse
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
    # 9️⃣  Undo gene‑wise centering / scaling
    # ------------------------------------------------------------------
    X_imp = X_imp * gene_std + gene_mean           # back to library‑normalised VST space

    # ------------------------------------------------------------------
    # 🔟  Undo library normalisation (multiply by the original VST library size)
    # ------------------------------------------------------------------
    # libsize has shape (cells,); we need to broadcast over genes
    X_imp = scp_utils.matrix_vector_elementwise_multiply(
        X_imp, libsize, axis=0
    )  # each row × its original VST library sum

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse variance‑stabilising transform → approximate raw counts
    # ------------------------------------------------------------------
    X_imp = _vst_inverse(X_imp, method=vst)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Optional column‑wise rescaling (preserve gene totals)
    # ------------------------------------------------------------------
    if column_rescale:
        # original gene totals (raw counts)
        gene_sum_original = X.sum(axis=0)
        gene_sum_denoised = X_imp.sum(axis=0)

        # avoid division by zero
        scale_factor = np.where(
            gene_sum_denoised > 0,
            gene_sum_original / gene_sum_denoised,
            1.0,
        )
        scale_factor = np.clip(scale_factor, 1.0 / colscale_clip, colscale_clip)
        X_imp = X_imp * scale_factor  # broadcast over rows

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Shrink very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if shrink_thresh > 0:
        X_imp[X_imp < shrink_thresh] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    X_imp[X_imp < 0] = 0.0

    if verbose:
        print("[magic_denoise] Finished – denoised matrix sum:",
              X_imp.sum())

    return X_imp
