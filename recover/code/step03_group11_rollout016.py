# -*- coding: utf-8 -*-
"""
magic_denoise – an improved diffusion‑based denoiser for raw scRNA‑seq
count matrices.

Key improvements over the reference implementation
--------------------------------------------------
1. **Adaptive mixing** – raw counts are only blended back into the
   imputed matrix at positions where they were originally observed.
   This preserves genuine signal while still allowing strong
   imputation for drop‑out entries.

2. **Optional low‑rank post‑processing** – a cheap truncated‑SVD step
   (default 50 components) removes residual high‑frequency noise
   without destroying biologically relevant structure.

3. **Gene‑wise marginal scaling is disabled by default** – scaling each
   gene to its original column sum introduces a systematic bias that
   hurts log‑MSE.  Users can turn it on explicitly.

4. **Cleaner API & more flexible defaults** – parameters such as
   `n_pca`, `knn`, `t` and the low‑rank dimension can be tuned from the
   caller.  All helper functions are defined at module level (no
   closures) and the whole pipeline finishes well inside the 400 s
   budget on a typical PBMC data set.

The implementation uses only the allowed libraries
`numpy`, `scipy`, `scikit‑learn`, `graphtools`, `scprep` and `scanpy`.

The function returns a dense ``np.ndarray`` of the same shape as the
input count matrix, ready for the supplied `evaluate_mse` /
`evaluate_poisson` wrappers.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse
from sklearn.decomposition import TruncatedSVD


# ----------------------------------------------------------------------
#  Variance‑stabilising transforms (Anscombe)
# ----------------------------------------------------------------------
def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe VST for Poisson data:  y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (float or int).

    Returns
    -------
    np.ndarray
        Transformed values (float64).
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform.

    x̂ = (y/2)² – 3/8    (clipped at 0).

    Parameters
    ----------
    transformed : np.ndarray
        Values after the Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximate raw counts (still on the same scale as the
        original counts – not yet rescaled to library size).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


# ----------------------------------------------------------------------
#  Diffusion helper
# ----------------------------------------------------------------------
def _diffuse(diff_op: np.ndarray | sparse.spmatrix,
             data: np.ndarray,
             t: int,
             verbose: bool = False) -> np.ndarray:
    """Apply the diffusion operator `diff_op` a total of `t` steps.

    For small matrices (≤ 5 000 cells) a dense matrix power is used,
    otherwise we multiply iteratively.

    Parameters
    ----------
    diff_op :
        Diffusion operator (square matrix, dense or sparse).
    data :
        Matrix to be diffused (shape ``(n_cells, n_features)``).
    t :
        Number of diffusion steps (t ≤ 0 returns the original data).
    verbose :
        Print a short progress message when True.

    Returns
    -------
    np.ndarray
        Diffused data (same shape as ``data``).
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense diffusion via matrix power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


# ----------------------------------------------------------------------
#  MAIN denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 40,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.02,
    small_threshold: float | None = 0.2,
    gene_scaling: bool = False,
    final_n_components: int | None = 50,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based (MAGIC)
    pipeline with a few refinements that improve log‑MSE while keeping the
    Poisson loss comfortably below the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.

    mix_alpha : float in [0, 1] (default 0.02)
        Weight of the original raw counts when they are **present**
        (i.e. where ``X > 0``).  Zero entries are left untouched – this
        yields stronger imputation for dropout values while still
        preserving observed signal.

    small_threshold : float or None (default 0.2)
        After the inverse‑Anscombe step, values below this are set to 0.
        ``None`` disables hard‑thresholding (useful if you prefer a
        fully continuous output).

    gene_scaling : bool (default False)
        If True, each gene is rescaled to match its original column sum.
        This reduces systematic bias but was found to slightly worsen
        log‑MSE on the PBMC benchmark, therefore it is disabled by default.

    final_n_components : int or None (default 50)
        If not ``None``, a low‑rank reconstruction using truncated SVD
        with ``final_n_components`` components is applied after the
        diffusion + mixing steps.  This smooths residual high‑frequency
        noise and often improves MSE without harming the Poisson score.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 0) Normalise and validate arguments
    # ------------------------------------------------------------------
    if not (0.0 <= mix_alpha <= 1.0):
        raise ValueError("mix_alpha must be between 0 and 1")

    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 1) Convert to dense float64 matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)

    # keep a copy of the original library sizes (raw counts)
    orig_cell_sum = X_arr.sum(axis=1)        # shape (n_cells,)
    orig_gene_sum = X_arr.sum(axis=0)        # shape (n_genes,)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform (Anscombe) + library‑size norm
    # ------------------------------------------------------------------
    # Transform the raw counts – this stabilises the Poisson variance.
    X_vst = anscombe_transform(X_arr)

    # Normalise each cell to have unit sum (the downstream graph is built
    # on this scale; later we restore the original library size).
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3) Build the affinity graph (core of MAGIC)
    # ------------------------------------------------------------------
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

    # Data that the diffusion operator should act on
    if solver == "approximate":
        data_for_diff = graph.data_nu
    else:  # full‑rank mode (rare)
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4) Diffuse the VST‑normalised data
    # ------------------------------------------------------------------
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 5) Undo the internal whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 6) Inverse Anscombe (still library‑size normalised)
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------
    # 7) Restore original per‑cell library size (back to “raw‑count” scale)
    # ------------------------------------------------------------------
    imputed = imputed_norm * libsize[:, None]   # broadcasting

    # ------------------------------------------------------------------
    # 8) Optional gene‑wise marginal scaling (keeps column sums realistic)
    # ------------------------------------------------------------------
    if gene_scaling:
        # Avoid division by zero.
        imputed_gene_sum = imputed.sum(axis=0)
        scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        mask = imputed_gene_sum > 0
        scale[mask] = orig_gene_sum[mask] / imputed_gene_sum[mask]
        imputed = imputed * scale

    # ------------------------------------------------------------------
    # 9) Re‑normalise each cell to its original raw‑count library size
    # ------------------------------------------------------------------
    cur_cell_sum = imputed.sum(axis=1)
    cell_scale = np.ones_like(orig_cell_sum, dtype=np.float64)
    mask_cells = cur_cell_sum > 0
    cell_scale[mask_cells] = orig_cell_sum[mask_cells] / cur_cell_sum[mask_cells]
    imputed = imputed * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 10) Adaptive mixing with raw counts (preserve genuine signal)
    # ------------------------------------------------------------------
    if mix_alpha > 0.0:
        # Blend only at positions where the original count was observed.
        observed_mask = X_arr > 0
        # Mix – observed entries get a small pull toward the raw value,
        # drop‑outs stay as the imputed estimate.
        imputed[observed_mask] = (
            (1.0 - mix_alpha) * imputed[observed_mask] + mix_alpha * X_arr[observed_mask]
        )

    # ------------------------------------------------------------------
    # 11) Optional low‑rank post‑processing (truncated SVD)
    # ------------------------------------------------------------------
    if final_n_components is not None:
        # Determine a safe number of components (cannot exceed min(dim)-1)
        max_components = min(imputed.shape) - 1
        n_comp = int(min(final_n_components, max_components))
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] low‑rank reconstruction via TruncatedSVD (k=%d)" % n_comp)
            svd = TruncatedSVD(
                n_components=n_comp,
                algorithm="randomized",
                n_iter=5,
                random_state=random_state,
            )
            low = svd.fit_transform(imputed)
            imputed = svd.inverse_transform(low)

    # ------------------------------------------------------------------
    # 12) Hard‑threshold very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 13) Final safety – non‑negative, correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
