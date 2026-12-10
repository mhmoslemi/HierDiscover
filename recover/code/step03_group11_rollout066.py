# -*- coding: utf-8 -*-

"""
Improved MAGIC‑style denoiser for raw scRNA‑seq count matrices.

The function follows the “reverse‑normalisation” recipe that works best
for the Poisson loss used in the competition:
    1. Variance‑stabilising (Anscombe) transform on raw counts.
    2. Library‑size normalisation (each cell → sum = 1).
    3. Build a k‑NN affinity graph *only* on highly‑variable genes.
    4. Diffuse the *full* normalised matrix with the learned diffusion
       operator (t diffusion steps).
    5. Undo the library‑size normalisation and the Anscombe transform.
    6. Optional gene‑wise marginal scaling (clipped to avoid extreme
       corrections) and a final per‑cell scaling back to the original
       library size.
    7. Tiny mixing with the raw counts and hard‑thresholding of very
       small values (helps the Poisson loss).

The implementation relies only on numpy, scipy, scikit‑learn,
graphtools and scprep (all allowed libraries).  All helper functions
are defined at the top level – no closures or lambdas.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from typing import Optional, Union

# ----------------------------------------------------------------------
# Helper functions (Anscombe VST and its analytic inverse)
# ----------------------------------------------------------------------


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.
    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (non‑negative).

    Returns
    -------
    np.ndarray
        Transformed values (float64).
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform.
    x̂ = (y/2)^2 - 3/8   (clipped at 0).

    Parameters
    ----------
    transformed : np.ndarray
        Anscombe‑transformed data.

    Returns
    -------
    np.ndarray
        Approximate raw counts (float64, non‑negative).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """
    Apply a diffusion operator `t` times.
    For ≤ 5 000 cells we use an explicit matrix power, otherwise we
    multiply iteratively (both are cheap on the PBMC size range).

    Parameters
    ----------
    diff_op : np.ndarray or scipy.sparse.spmatrix
        Square diffusion matrix (row‑stochastic).
    data : np.ndarray
        Data to be diffused – shape (n_cells, n_features).
    t : int
        Number of diffusion steps (t ≥ 1).
    verbose : bool, optional
        Print a short progress message.

    Returns
    -------
    np.ndarray
        Diffused data, same shape as `data`.
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print(f"[magic_denoise] dense matrix power (t={t})")
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print(f"[magic_denoise] iterative diffusion (t={t})")
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 40,
    t: int = 2,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.02,
    small_threshold: Optional[float] = 0.2,
    gene_scaling: bool = True,
    gene_scaling_clip: Optional[float] = 2.0,
    hvgs_frac: float = 0.25,
    hvgs_max: int = 3000,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrices with a diffusion‑based pipeline
    (MAGIC) that has been tuned for the competition’s Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).  Must be non‑negative.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Standard MAGIC hyper‑parameters.
    mix_alpha : float, default 0.02
        Weight of the original raw counts added back after diffusion.
        0 → pure diffusion; 1 → no diffusion.
    small_threshold : float or None, default 0.2
        After the inverse‑Anscombe step, values below this are set to 0.
        ``None`` disables hard‑thresholding (not recommended for Poisson).
    gene_scaling : bool, default True
        If True, rescale each gene to match its original column‑sum.
    gene_scaling_clip : float or None, default 2.0
        Clip gene‑wise scaling factors to the interval
        ``[1/clip, clip]`` to avoid extreme corrections.
    hvgs_frac : float, default 0.25
        Fraction of genes to keep as highly‑variable when constructing the
        affinity graph.  Ignored if the absolute number (see `hvgs_max`)
        exceeds the number of genes.
    hvgs_max : int, default 3000
        Upper bound on the number of HVGs.  If the dataset has fewer genes
        than this value the algorithm will use all genes.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Floating‑point matrix of denoised (approximate) raw counts.
    """
    # ------------------------------------------------------------------
    # 1) Convert to dense float64 array (required for the Anscombe step)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    if np.any(X_arr < 0):
        raise ValueError("Input count matrix contains negative values.")

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising (Anscombe) transform
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)

    # ------------------------------------------------------------------
    # 3) Library‑size normalise – each cell → sum = 1 (VST space)
    # ------------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # libsize.shape == (n_cells,)

    # ------------------------------------------------------------------
    # 4) Select highly‑variable genes for graph construction
    # ------------------------------------------------------------------
    n_cells, n_genes = X_norm.shape
    # Determine number of HVGs
    hvgs_n = min(hvgs_max, int(hvgs_frac * n_genes))
    if hvgs_n < n_genes:
        # variance across cells (after library normalisation)
        gene_var = X_norm.var(axis=0)
        hvgs_idx = np.argpartition(gene_var, -hvgs_n)[-hvgs_n:]
        # Ensure deterministic ordering for reproducibility
        hvgs_idx = np.sort(hvgs_idx)
        graph_input = X_norm[:, hvgs_idx]
    else:
        hvgs_idx = np.arange(n_genes)
        graph_input = X_norm

    # ------------------------------------------------------------------
    # 5) Build the diffusion graph on the HVGs
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # ``n_pca`` should not exceed the dimensionality of the graph input
    effective_n_pca = n_pca if graph_input.shape[1] > n_pca else None

    graph = graphtools.Graph(
        graph_input,
        n_pca=effective_n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )
    diff_op = graph.diff_op  # shape (n_cells, n_cells)

    # ------------------------------------------------------------------
    # 6) Diffuse the *full* normalised matrix (not just the HVGs)
    # ------------------------------------------------------------------
    diffused_norm = _diffuse(diff_op, X_norm, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 7) Undo library‑size normalisation (back to VST‑space counts)
    # ------------------------------------------------------------------
    imputed_vst = diffused_norm * libsize[:, None]

    # ------------------------------------------------------------------
    # 8) Inverse Anscombe transform → approximate raw counts
    # ------------------------------------------------------------------
    imputed_counts = inverse_anscombe_transform(imputed_vst)

    # ------------------------------------------------------------------
    # 9) Gene‑wise marginal scaling (optional, with clipping)
    # ------------------------------------------------------------------
    if gene_scaling:
        orig_gene_sum = X_arr.sum(axis=0)          # (n_genes,)
        imputed_gene_sum = imputed_counts.sum(axis=0)

        # Avoid division by zero – if a gene had zero sum originally we
        # simply keep it at zero after scaling.
        gene_scale = np.ones_like(orig_gene_sum, dtype=np.float64)

        mask = imputed_gene_sum > 0
        # Compute scaling factor = original_sum / imputed_sum where possible
        gene_scale[mask] = (
            orig_gene_sum[mask] / imputed_gene_sum[mask]
        )

        if gene_scaling_clip is not None:
            lower = 1.0 / gene_scaling_clip
            upper = gene_scaling_clip
            gene_scale = np.clip(gene_scale, lower, upper)

        # Broadcast scaling across cells
        imputed_counts = imputed_counts * gene_scale

    # ------------------------------------------------------------------
    # 10) Re‑scale each cell to its original library size (raw counts)
    # ------------------------------------------------------------------
    orig_cell_sum = X_arr.sum(axis=1)               # (n_cells,)
    cur_cell_sum = imputed_counts.sum(axis=1)

    cell_scale = np.ones_like(orig_cell_sum, dtype=np.float64)
    cell_mask = cur_cell_sum > 0
    cell_scale[cell_mask] = (
        orig_cell_sum[cell_mask] / cur_cell_sum[cell_mask]
    )

    imputed_counts = imputed_counts * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 11) Tiny mixing with the original raw matrix (bias‑variance tradeoff)
    # ------------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1.")
        imputed_counts = (1.0 - mix_alpha) * imputed_counts + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 12) Hard‑threshold very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed_counts[imputed_counts < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 13) Final safety – enforce non‑negativity & correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed_counts, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
