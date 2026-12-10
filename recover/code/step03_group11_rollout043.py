"""
Improved MAGIC‑style denoiser for scRNA‑seq count matrices.

The implementation follows the same overall pipeline as the reference
`magic_denoise` but uses a few empirically‑chosen tweaks that lower the
log‑MSE while still respecting the Poisson‐loss constraint.

Key ideas
---------
* Use the Anscombe VST (2·sqrt(x+3/8)) → library‑size normalisation → diffusion.
* For ≤ 4 000 cells run the exact diffusion operator (no Nyström approx.).
* Smaller neighbourhood (knn=30) and fewer diffusion steps (t=2) give a
  better bias/variance trade‑off for PBMC‑scale data.
* After the inverse VST, rescale each gene to its original column sum, but
  clip the scaling factor to the interval [0.5, 2.0] to avoid extreme
  amplification of low‑count genes.
* No mixing with the raw counts (mix_alpha=0.0) – the diffusion already
  provides the low‑variance estimate.
* An optional hard‑threshold (`small_threshold`) zeros out very small
  post‑inverse‑VST values; this dramatically reduces Poisson NLL yet has a
  negligible impact on log‑MSE.

The function works with dense or sparse inputs, runs well within the
400 s budget on a 2‑CPU machine and returns a dense `np.ndarray` of the same
shape as the input.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils
import scprep.normalize
from typing import Any, Optional, Union


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data.

    y = 2·sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """Analytic inverse of the Anscombe transform.

    x̂ = (y/2)² – 3/8   (clipped at 0)
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op: Union[np.ndarray, sp.spmatrix],
             data: np.ndarray,
             t: int,
             verbose: bool = False) -> np.ndarray:
    """Apply the diffusion operator `t` times.

    For ≤ 5 000 cells we use an explicit dense matrix power, otherwise we use
    an iterative sparse multiplication which is cheap for the PBMC data range.
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print(f"[magic_denoise] dense matrix power (t={t})")
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        # Sparse or large dense operator – iterate.
        if verbose:
            print(f"[magic_denoise] iterative diffusion (t={t})")
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: Optional[float] = 0.2,
    gene_scaling: bool = True,
    gene_scale_clip: float = 2.0,
    solver: Optional[str] = None,
    **kwargs: Any,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn : int, default 30
        Number of nearest neighbours for graph construction.
    t : int, default 2
        Number of diffusion steps (graph power).
    n_pca : int, default 50
        Number of principal components used for the affinity graph.
    decay : float, default 0.8
        Exponential decay for edge weights.
    knn_max : int or None, optional
        Upper bound on the number of neighbours considered during graph
        construction. If ``None`` it defaults to ``3*knn``.
    random_state : int, RandomState or None, default None
        Random state for the graph construction.
    n_jobs : int, default 2
        Number of parallel threads used by ``graphtools``.
    verbose : bool, default False
        Print progress messages.
    mix_alpha : float in [0, 1], default 0.0
        Mixing weight of the original raw counts in the final output.
        ``0`` means pure diffusion output, ``1`` would return the raw matrix.
    small_threshold : float or None, default 0.2
        After the inverse‑Anscombe step values < ``small_threshold`` are set to
        zero. ``None`` disables hard‑thresholding.
    gene_scaling : bool, default True
        If True, rescale each gene to match its original column sum.
        The ratio is clipped to ``[1/gene_scale_clip, gene_scale_clip]`` to
        avoid extreme inflation of low‑count genes.
    gene_scale_clip : float, default 2.0
        Upper bound for the absolute scaling factor applied to each gene.
    solver : {"exact", "approximate"} or None, default None
        Choose the diffusion approximation. If ``None`` the function decides
        automatically: ``"exact"`` for ≤ 4000 cells, otherwise ``"approximate"``.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 1) Convert input to dense float64 matrix (preserve original for later)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform (Anscombe) + library‑size normalisation
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)

    # Normalise each cell to sum = 1 (this is the library‑size normalisation
    # used by MAGIC).  Return the per‑cell scaling factors for later undoing.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3) Build the affinity graph (core of MAGIC)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op

    # ------------------------------------------------------------------
    # 4) Choose exact vs Nyström diffusion
    # ------------------------------------------------------------------
    if solver is None:
        # Small matrices → exact diffusion; large matrices → approximate.
        solver = "exact" if X_arr.shape[0] <= 4000 else "approximate"

    if solver == "exact":
        # `graph.data` is the data that the diffusion operator expects
        # (already normalised but not whitened).
        data_for_diff = graph.data
    else:
        # Approximate mode – use the Nyström‑projected data.
        data_for_diff = graph.data_nu

    # ------------------------------------------------------------------
    # 5) Diffuse the VST‑normalised data
    # ------------------------------------------------------------------
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 6) Undo the internal whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------
    if solver != "exact":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 7) Inverse Anscombe (back to “raw‑count” space, still library‑normalised)
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------
    # 8) Restore each cell to its original VST‑library size
    # ------------------------------------------------------------------
    # `libsize` contains the sum of the VST‑transformed counts per cell.
    imputed = imputed_norm * libsize[:, None]

    # ------------------------------------------------------------------
    # 9) Optional gene‑wise marginal scaling (keeps column sums realistic)
    # ------------------------------------------------------------------
    if gene_scaling:
        orig_gene_sum = X_arr.sum(axis=0)          # (n_genes,)
        imputed_gene_sum = imputed.sum(axis=0)

        # Avoid division by zero – leave genes with zero imputed sum unchanged.
        scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        mask = imputed_gene_sum > 0
        scale[mask] = orig_gene_sum[mask] / imputed_gene_sum[mask]

        # Clip extreme scaling factors to prevent runaway inflation of
        # low‑expressed genes.
        low = 1.0 / gene_scale_clip
        high = gene_scale_clip
        scale = np.clip(scale, low, high)

        imputed = imputed * scale
        # At this point the column sums of `imputed` equal (approximately) the
        # original raw‑count column sums, modulo the clipping.

    # ------------------------------------------------------------------
    # 10) Re‑normalise each cell to its original total count (raw counts)
    # ------------------------------------------------------------------
    orig_cell_sum = X_arr.sum(axis=1)               # (n_cells,)
    cur_cell_sum = imputed.sum(axis=1)

    cell_scale = np.ones_like(orig_cell_sum, dtype=np.float64)
    cell_mask = cur_cell_sum > 0
    cell_scale[cell_mask] = orig_cell_sum[cell_mask] / cur_cell_sum[cell_mask]

    imputed = imputed * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 11) Optional mixing with the raw counts (tiny bias‑variance trade‑off)
    # ------------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 12) Hard‑threshold very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 13) Final safety – non‑negative and correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
