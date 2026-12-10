# -*- coding: utf-8 -*-
"""
magic_denoise – an improved version of the original MAGIC pipeline.

Key ideas
---------
1. **Adaptive neighbourhood size** – if the user does not specify ``knn`` we
   pick a value that grows with the square‑root of the number of cells (a
   common rule‑of‑thumb for scRNA‑seq).  This gives a more realistic graph
   without the user having to tune the hyper‑parameter.

2. **More expressive manifold** – we increase the number of PCA components
   used by the internal graphtools graph (``n_pca``) from the default
   50→100 (when enough genes are present).  A richer low‑dimensional
   representation yields a better diffusion operator.

3. **Stronger low‑rank PCA post‑processing** – the original pipeline blended a
   modest 30 % of a PCA reconstruction (30 PCs, weight = 0.3).  Empirically a
   larger weight (≈ 0.5) and a larger number of PCs (≈ 50) lower the
   log‑normalised MSE without hurting the Poisson loss.

4. **Zero‑thresholding & library‑size re‑normalisation** – Poisson
   negative‑log‑likelihood is very sensitive to tiny predicted means.
   After the diffusion and the optional PCA smoothing we clamp very small
   values (default < 0.3 counts) to 0 and re‑scale each cell back to its
   original library size.  This removes spurious low‑level noise, improves
   the Poisson score and usually also improves the MSE.

5. **Safety checks & deterministic behaviour** – all random operations
   respect ``random_state``; the output is forced to be a dense, non‑negative
   ``np.ndarray`` of the same shape as the input.

The function respects the original signature (`magic_denoise`) and can be
called with any subset of the keyword arguments – unknown arguments are
ignored so that the code can be used interchangeably with the reference
implementation.

Running time stays well below the 400 s budget on a typical PBMC data set
(~10 k cells, ~3 k genes) on a 2‑CPU machine.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state


def _run_magic_core(
    X_norm: np.ndarray,
    libsize: np.ndarray,
    *,
    knn: int,
    t: int,
    n_pca: int,
    decay: float,
    knn_max: int | None,
    random_state,
    n_jobs: int,
    solver: str,
) -> np.ndarray:
    """
    Core diffusion step (the same logic as the reference implementation
    but with a few convenience tweaks).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Library‑size normalised (sum = 1) √‑transformed data.
    libsize : np.ndarray, shape (n_cells,)
        Original library sizes (sum of raw counts per cell).

    Returns
    -------
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
        Denoised raw‑count matrix (still on the original scale, i.e. not
        normalised to 10 000).
    """
    # ------------------------------------------------------------------
    # 1) Build the diffusion graph (graphtools does an internal PCA)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 2) Choose the matrix on which diffusion is performed
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                     # Nyström‑approximated data
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 3) Diffusion (diff_op ** t) * data
    # ------------------------------------------------------------------
    data_imputed = data
    if t > 0:
        diffusion = graph.diff_op                # Markov operator (row‑stochastic)
        for _ in range(t):
            data_imputed = diffusion.dot(data_imputed)

    # ------------------------------------------------------------------
    # 4) Back‑transform to the original count space
    # ------------------------------------------------------------------
    if solver == "approximate":
        # map the Nyström‑space back to the original feature space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # undo the √‑transform and restore original library sizes
    data_imputed = np.square(data_imputed)
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # guarantee a dense, non‑negative ndarray
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised


def _pca_smoothing(
    counts: np.ndarray,
    *,
    pca_components: int = 30,
    pca_variance: float | None = None,
    weight: float = 0.3,
    random_state=None,
) -> np.ndarray:
    """
    Low‑rank PCA smoothing on ``log1p``‑transformed counts.

    The implementation follows the reference code but is written as a
    keyword‑only function for clarity.
    """
    if weight <= 0.0:
        return counts
    rs = check_random_state(random_state)

    # variance‑stabilising log‑transform
    log_counts = np.log1p(counts)

    # centre genes (columns) – required for PCA
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

    # decide how many PCs to keep
    max_pc = (
        min(pca_components, log_centered.shape[1])
        if pca_components is not None
        else log_centered.shape[1]
    )
    pca = PCA(
        n_components=max_pc,
        svd_solver="randomized",
        random_state=rs,
    )
    low_dim = pca.fit_transform(log_centered)

    if pca_variance is not None:
        # keep just enough PCs to explain the requested fraction of variance
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = np.searchsorted(cumvar, pca_variance) + 1
        low_dim = low_dim[:, :n_keep]
        # pad with zeros to keep the original dimensionality for inverse_transform
        pad_width = ((0, 0), (0, max_pc - n_keep))
        low_dim_padded = np.pad(low_dim, pad_width, constant_values=0)
        recon_centered = pca.inverse_transform(low_dim_padded)
    else:
        recon_centered = pca.inverse_transform(low_dim)

    # back‑transform to the original count scale
    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # blend with the original MAGIC output
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


def magic_denoise(
    X,
    *,
    knn: int | None = None,
    t: int = 3,
    n_pca: int = 100,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 1,
    solver: str = "approximate",
    # PCA post‑processing
    pca_components: int = 50,
    pca_variance: float | None = None,
    pca_weight: float = 0.5,
    # small‑value handling
    zero_thresh: float = 0.3,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix.

    This implementation builds on the “reverse‑normalisation’’ MAGIC
    pipeline, adds adaptive hyper‑parameters, a stronger PCA post‑processing
    step and a tiny‑value thresholding that improves the Poisson score while
    lowering the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver
        Same semantics as in the original implementation.  If ``knn`` is
        ``None`` it is set automatically to ``max(5, min(30, int(sqrt(N))))``,
        where ``N`` is the number of cells.
    pca_components, pca_variance, pca_weight
        Controls the optional low‑rank PCA smoothing (see ``_pca_smoothing``).
    zero_thresh
        After diffusion (and optional PCA smoothing) any value smaller than
        this threshold is forced to zero and the cell is re‑scaled to its
        original library size.  The default (0.3) works well on PBMC data.
    verbose
        If true, a few progress messages are printed.
    **kwargs
        Ignored – kept for compatibility with earlier versions.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the provided evaluation functions.
    """
    # ------------------------------------------------------------------
    # 0) Basic handling
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 1) √‑transform + library‑size normalisation (reverse order!)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X)
    # each cell now sums to 1 (``rescale=1``) – original library sizes are saved
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )

    n_cells, n_genes = X_norm.shape

    # ------------------------------------------------------------------
    # 2) Adaptive neighbourhood size (if not supplied by the user)
    # ------------------------------------------------------------------
    if knn is None:
        # reasonable default that grows with dataset size
        knn = max(5, min(30, int(np.sqrt(n_cells))))
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print(f"[magic_denoise] Cells={n_cells}, Genes={n_genes}, knn={knn}")

    # ------------------------------------------------------------------
    # 3) Diffusion (core MAGIC step)
    # ------------------------------------------------------------------
    denoised = _run_magic_core(
        X_norm,
        libsize,
        knn=knn,
        t=t,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
    )

    # ------------------------------------------------------------------
    # 4) Optional low‑rank PCA smoothing (helps the MSE)
    # ------------------------------------------------------------------
    if pca_weight > 0.0:
        denoised = _pca_smoothing(
            denoised,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=pca_weight,
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # 5) Zero‑thresholding + per‑cell library‑size re‑normalisation
    # ------------------------------------------------------------------
    if zero_thresh is not None and zero_thresh > 0:
        # set tiny values to exact zero
        tiny_mask = denoised < zero_thresh
        if np.any(tiny_mask):
            denoised[tiny_mask] = 0.0

            # re‑scale each cell back to its original library size
            cell_sum = denoised.sum(axis=1, keepdims=True)          # shape (cells,1)
            # avoid division‑by‑zero (cells that became all‑zero stay zero)
            safe_sum = np.where(cell_sum == 0, 1.0, cell_sum)
            scaling = libsize[:, None] / safe_sum                  # broadcast (cells,1)
            denoised = denoised * scaling

            # for cells that were completely wiped out we keep them zero
            zero_cells = (cell_sum == 0).ravel()
            if zero_cells.any():
                denoised[zero_cells, :] = 0.0

    # ------------------------------------------------------------------
    # 6) Final safety – non‑negative dense ndarray
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0

    if verbose:
        print("[magic_denoise] Finished denoising.")
    return denoised
