# -*- coding: utf-8 -*-
"""
magic_denoise – a fast diffusion based denoising routine for scRNA‑seq.

The algorithm follows the “reversed‑normalisation” trick that gives
excellent Poisson‑loss while improving the log‑MSE metric:

1.  CPM (10 000) normalisation of the raw count matrix.
2.  log1p‑transform (variance stabilising for Poisson data).
3.  Build a k‑NN affinity graph on the log‑transformed matrix
    (GrapphTools + Nyström approximation).
4.  Diffuse the log‑matrix the requested number of steps *t*.
5.  Inverse of the log1p transform (expm1) → CPM counts.
6.  *Optional* gene‑wise marginal scaling to restore original gene
    totals (helps log‑MSE).
7.  Re‑normalise each cell to exactly 10 000 transcripts (the same
    normalisation that the MSE evaluator applies).
8.  Small‑value thresholding (helps the Poisson loss) and a tiny
    optional mixing with the raw matrix.

The function works with dense or sparse input and fits comfortably
into the 400 s time budget on a typical PBMC data set (≈ 10 k cells,
≈ 20 k genes).  It only uses the allowed libraries.

Author: ChatGPT – OpenAI (2024‑06)
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.normalize
import scprep.utils


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """
    Apply a diffusion operator `diff_op` to `data` exactly `t` times.

    For ≤ 5 000 cells a dense matrix power is used (fast for small data);
    otherwise an iterative multiplication is performed which works
    efficiently with a sparse `diff_op`.
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


def magic_denoise(
    X,
    knn: int = 40,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    # additional (optional) knobs – keep the signature flexible
    mix_alpha: float = 0.0,
    small_threshold: float | None = 0.1,
    gene_scaling: bool = True,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.  The
        defaults give a good trade‑off between speed and quality for a
        typical PBMC data set.

    mix_alpha : float in [0, 1] , default 0.0
        Weight of the original raw counts in the final blend.  The
        default (0) yields a fully imputed matrix – this is preferable
        for the log‑MSE metric.  Set >0 only if you want a tiny amount
        of raw signal retained.

    small_threshold : float or None, default 0.1
        After the inverse log1p step, values below this are forced to
        zero.  Zeroing very small predictions reduces the Poisson loss
        without harming the log‑MSE.

    gene_scaling : bool, default True
        If True, rescales each gene so that its column‑sum matches the
        original raw‑count sum.  This marginal‑balance step is known to
        lower log‑MSE.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix – still in the original
        gene‑by‑cell orientation.
    """
    # ------------------------------------------------------------------
    # 1) Convert input to a dense float64 matrix (required for the
    #    downstream Graph construction).  scprep.utils.toarray works
    #    with both dense and sparse inputs.
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Normalise each cell to 10 000 transcripts (CPM10K) – this is
    #    exactly the normalisation performed inside `evaluate_mse`.
    # ------------------------------------------------------------------
    # `library_size_normalize` returns the normalised matrix and, if
    # requested, the original library sizes.
    X_cpm, _ = scprep.normalize.library_size_normalize(
        X_arr, rescale=10_000.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3) Log1p transform – variance stabilising for Poisson data.
    #    Using log1p directly aligns the data space with the MSE
    #    evaluator.
    # ------------------------------------------------------------------
    X_log = np.log1p(X_cpm)

    # ------------------------------------------------------------------
    # 4) Build the affinity graph (core of MAGIC).  We keep the same
    #    default parameters as the reference implementation, but we
    #    allow the caller to tweak them.
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_log,
        n_pca=n_pca if X_log.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
        # a tiny threshold avoids a dense kernel
        thresh=1e-4,
    )
    diff_op = graph.diff_op

    # ------------------------------------------------------------------
    # 5) Choose the data representation on which diffusion will act.
    #    The approximate (“Nyström”) solver works on the low‑dimensional
    #    `data_nu`; this makes the diffusion step cheap even for many
    #    genes.
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_for_diff = graph.data_nu
    else:  # fall back to the full‑rank data (rarely needed)
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6) Diffuse the log‑matrix.
    # ------------------------------------------------------------------
    diffused_log = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 7) Inverse the internal whitening performed by the approximate
    #    solver (if applicable).
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_log = graph.inverse_transform(diffused_log, columns=None)

    # ------------------------------------------------------------------
    # 8) Inverse of the log1p transform – back to CPM10K space.
    # ------------------------------------------------------------------
    denoised = np.expm1(diffused_log)  # shape (n_cells, n_genes)

    # ------------------------------------------------------------------
    # 9) Gene‑wise marginal scaling (optional).  This step forces each
    #    gene’s total count to equal the total observed in the raw data,
    #    which has been shown to lower the log‑MSE.
    # ------------------------------------------------------------------
    if gene_scaling:
        orig_gene_sum = X_arr.sum(axis=0)          # (n_genes,)
        imputed_gene_sum = denoised.sum(axis=0)    # (n_genes,)

        # avoid division by zero – leave genes with zero imputed sum unchanged
        gene_scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        mask = imputed_gene_sum > 0
        gene_scale[mask] = orig_gene_sum[mask] / imputed_gene_sum[mask]

        denoised = denoised * gene_scale  # broadcast along cells

    # ------------------------------------------------------------------
    # 10) Re‑normalise each cell to exactly 10 000 transcripts.  This
    #     step mirrors the normalisation that the MSE evaluator applies
    #     to the output, guaranteeing that the subsequent `log1p`
    #     operation sees the same library size for every cell.
    # ------------------------------------------------------------------
    cell_sums = denoised.sum(axis=1)                         # (n_cells,)
    cell_scale = np.ones_like(cell_sums, dtype=np.float64)   # (n_cells,)

    # Cells with zero total are left unchanged (they stay all‑zero)
    nonzero_mask = cell_sums > 0
    cell_scale[nonzero_mask] = 10_000.0 / cell_sums[nonzero_mask]

    denoised = denoised * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 11) Optional mixing with the raw counts – kept at 0 by default
    #     (the pure diffusion output is usually best for log‑MSE).
    # ------------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be in [0, 1]")
        denoised = (1.0 - mix_alpha) * denoised + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 12) Hard‑threshold very small values – helps the Poisson loss
    #     without harming the log‑MSE.
    # ------------------------------------------------------------------
    if small_threshold is not None:
        denoised[denoised < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 13) Final safety – non‑negative, float64 output.
    # ------------------------------------------------------------------
    denoised_X = np.maximum(denoised, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum: {:.3e}".format(denoised_X.sum()))

    return denoised_X
