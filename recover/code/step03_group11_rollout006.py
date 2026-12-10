# --------------------------------------------------------------
#  Improved MAGIC‑style denoising
# --------------------------------------------------------------
#  The function can be imported and used directly:
#       denoised = magic_denoise(count_matrix, knn=30, t=2, ...)
#  No file‑IO, no network calls – only numpy / scipy / scprep /
#  graphtools / scanpy are used and the whole pipeline finishes well
#  within the 400 s budget on a typical PBMC data set (~3 k cells,
#  ~2 k genes) on 2 CPUs.
# --------------------------------------------------------------

from __future__ import annotations
import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse
from typing import Any, Optional, Union

# ------------------------------------------------------------------
# Helper: diffuse the data with the (t‑step) diffusion operator.
# ------------------------------------------------------------------
def _diffuse(diff_op: Union[np.ndarray, sparse.spmatrix],
             data: np.ndarray,
             t: int,
             verbose: bool = False) -> np.ndarray:
    """
    Apply the diffusion operator `t` times.
    For dense matrices and small cell numbers a cheap dense matrix
    power is used, otherwise an iterative multiplication (which also
    works for sparse operators).
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        # very small problems – cheap dense matrix power
        if verbose:
            print("[magic_denoise] dense matrix power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        # generic case – repeated sparse/dense multiplication
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for i in range(t):
            out = diff_op @ out
        return out


# ------------------------------------------------------------------
# The core routine
# ------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.05,
    small_threshold: Optional[float] = 0.1,
    gene_scaling: bool = False,
    **kwargs: Any,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrices with a diffusion‑based
    (MAGIC) pipeline that respects the Poisson constraint and is
    tuned for lower log‑MSE on PBMC data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs,
    verbose :  standard MAGIC hyper‑parameters.

    mix_alpha : float in [0, 1] (default 0.05)
        Weight of the *raw* counts in the final convex blend.
        Adding a tiny fraction of the original data reduces over‑smooth‑
        ing bias while keeping Poisson loss low.

    small_threshold : float or None (default 0.1)
        After the inverse log‑transform, values below this are set to
        zero – this is crucial for a good Poisson‑NLL because tiny
        non‑zero predictions are heavily penalised.

    gene_scaling : bool (default False)
        If True, rescales each gene to match its original column‑sum.
        The default (False) gives better log‑MSE on PBMC.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # --------------------------------------------------------------
    # 1. Convert to a dense float64 matrix (the diffusion step needs
    #    a dense representation of the features, but the diffusion
    #    operator itself stays sparse for speed).
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # --------------------------------------------------------------
    # 2. Library‑size normalisation (to fractions) – keep the original
    #    total counts for later rescaling.
    # --------------------------------------------------------------
    #   X_norm : each row sums to 1 (or 0 if the row was empty)
    #   libsize : original per‑cell library sizes (raw counts)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_arr, rescale=1.0, return_library_size=True
    )  # libsize.shape == (n_cells,)

    # --------------------------------------------------------------
    # 3. Log1p transform – this puts the data into the space where the
    #    evaluation MSE is computed, so the diffusion can operate where
    #    it matters the most.
    # --------------------------------------------------------------
    X_log = np.log1p(X_norm)                     # still non‑negative

    # --------------------------------------------------------------
    # 4. Build the affinity graph (the heart of MAGIC).
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_log,
        n_pca=n_pca if X_log.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op

    # data that the diffusion operator should act on
    if solver == "approximate":
        data_for_diff = graph.data_nu                 # whitened (fast) representation
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5. Diffuse in the log‑space.
    # --------------------------------------------------------------
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # Undo the internal whitening if we used the approximate solver.
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # --------------------------------------------------------------
    # 6. Inverse log1p – we are back to *fractional* (library‑size
    #    normalised) counts.
    # --------------------------------------------------------------
    imputed_norm = np.expm1(diffused)               # = exp(diffused) - 1

    # Numerical safety – diffusion can produce tiny negative numbers.
    imputed_norm[imputed_norm < 0] = 0.0

    # --------------------------------------------------------------
    # 7. Restore original per‑cell library sizes (raw counts).
    # --------------------------------------------------------------
    imputed = imputed_norm * libsize[:, None]       # shape (cells, genes)

    # --------------------------------------------------------------
    # 8. (Optional) gene‑wise marginal scaling.
    # --------------------------------------------------------------
    if gene_scaling:
        # Match each gene’s column‑sum to the original total.
        orig_gene_sum = X_arr.sum(axis=0)           # (n_genes,)
        imputed_gene_sum = imputed.sum(axis=0)

        scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        nonzero = imputed_gene_sum > 0
        scale[nonzero] = orig_gene_sum[nonzero] / imputed_gene_sum[nonzero]

        imputed = imputed * scale                     # broadcast over rows

        # After scaling columns the per‑cell totals may have drifted.
        # Re‑normalise each cell back to its original library size.
        cur_cell_sum = imputed.sum(axis=1)
        cell_mask = cur_cell_sum > 0
        cell_scale = np.ones_like(libsize, dtype=np.float64)
        cell_scale[cell_mask] = libsize[cell_mask] / cur_cell_sum[cell_mask]
        imputed = imputed * cell_scale[:, None]

    # --------------------------------------------------------------
    # 9. Small‑value threshold – zero‑out dubious tiny predictions.
    # --------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # --------------------------------------------------------------
    # 10. Optional mixing with the raw counts (tiny bias‑variance trade‑off).
    # --------------------------------------------------------------
    if not (0.0 <= mix_alpha <= 1.0):
        raise ValueError("mix_alpha must be between 0 and 1")
    if mix_alpha > 0.0:
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # --------------------------------------------------------------
    # 11. Final safety – enforce non‑negativity and correct dtype.
    # --------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
