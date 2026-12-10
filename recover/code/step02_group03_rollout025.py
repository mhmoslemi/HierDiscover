# =============================================================================
#  Magic‑style diffusion denoiser (improved MSE, Poisson‑safe)
# =============================================================================
#  The function below follows the “reversed‑normalisation” pipeline,
#  adds an optional per‑gene scaling step and removes the raw‑mixing term.
#  It only uses the allowed libraries: numpy, scipy, scikit‑learn,
#  graphtools, scprep, scanpy.
# =============================================================================

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (float‑converted).

    Returns
    -------
    np.ndarray
        Transformed matrix, same shape as ``counts``.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """Analytic inverse of the Anscombe transform.

    x̂ = (y/2)² – 3/8

    The result is clipped at zero because of rounding errors.

    Parameters
    ----------
    transformed : np.ndarray
        Values after the Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximate (non‑negative) counts.
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """Apply the diffusion operator ``t`` times.

    For a small number of cells a dense matrix power is faster; otherwise we
    multiply iteratively.  ``diff_op`` can be a dense array or a scipy sparse
    matrix; ``data`` is a dense (n_cells, n_genes) matrix.
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix_power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


def _gene_scaling(imputed: np.ndarray,
                  raw: np.ndarray,
                  eps: float = 1e-12) -> np.ndarray:
    """Scale each gene so that its column‑sum matches the raw data.

    Parameters
    ----------
    imputed : np.ndarray
        Denoised count matrix (cells × genes) – any non‑negative float matrix.
    raw : np.ndarray
        Original raw count matrix (same shape as ``imputed``).
    eps : float
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray
        ``imputed`` after per‑gene linear scaling.
    """
    raw_gene_sum = raw.sum(axis=0)
    imputed_gene_sum = imputed.sum(axis=0)
    scale = raw_gene_sum / (imputed_gene_sum + eps)
    # broadcasting over rows
    return imputed * scale


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: float | None = None,
    gene_scaling: bool = True,
    eps: float = 1e-12,
    **kwargs,
):
    """Denoise raw scRNA‑seq counts using a MAGIC‑style diffusion.

    The algorithm follows the *reversed‑normalisation* trick that keeps the
    Poisson loss excellent, while the optional per‑gene scaling and the
    removal of raw‑mixing improve the log‑MSE on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw (integer) count matrix – dense or ``scipy.sparse``.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.
    mix_alpha : float in [0, 1] (default 0.0)
        Weight of the original raw matrix in the final blend.  The default
        (0.0) removes the noisy raw component and gives a lower MSE.
    small_threshold : float or None (default None)
        After the inverse VST, values smaller than this are set to exactly 0.
        ``None`` disables the hard threshold.
    gene_scaling : bool (default True)
        If True, each gene is linearly scaled so that its total expression
        matches the original raw total.  This corrects systematic bias and
        improves the log‑MSE without harming the Poisson score.
    eps : float
        Numerical stability constant for gene scaling.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.  All entries are non‑negative.
    """
    # ------------------------------------------------------------------ #
    # 1) Load data – ensure dense float64 representation
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------ #
    # 2) Variance‑stabilising transform (Anscombe) + library‑size normalise
    # ------------------------------------------------------------------ #
    X_vst = anscombe_transform(X_arr)

    # Normalise each cell to total = 1.0 (the exact scale does not matter,
    # because we later restore the original library sizes)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------ #
    # 3) Build the affinity graph (MAGIC core)
    # ------------------------------------------------------------------ #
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

    # choose which representation of the data is fed into the diffusion
    data_for_diff = (
        graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(graph.data)
    )

    # ------------------------------------------------------------------ #
    # 4) Diffuse (t steps on the graph)
    # ------------------------------------------------------------------ #
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------ #
    # 5) Undo the internal whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------ #
    # 6) Inverse Anscombe transform → back to (approximately) count space,
    #    still in the *library‑size normalised* units.
    # ------------------------------------------------------------------ #
    imputed_norm = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------ #
    # 7) Restore original cell library sizes
    # ------------------------------------------------------------------ #
    # libsize.shape == (n_cells,)
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_norm, libsize, axis=0
    )

    # ------------------------------------------------------------------ #
    # 8) Optional mixing with the raw matrix (bias‑variance trade‑off)
    # ------------------------------------------------------------------ #
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 9) Optional hard‑threshold of tiny values
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------ #
    # 10) Optional per‑gene scaling to match the raw gene totals
    # ------------------------------------------------------------------ #
    if gene_scaling:
        imputed = _gene_scaling(imputed, X_arr, eps=eps)

    # ------------------------------------------------------------------ #
    # 11) Re‑normalise each cell to its original library size.
    #      This mirrors the exact preprocessing performed before the MSE
    #      evaluation (normalize_total → log1p).
    # ------------------------------------------------------------------ #
    # After scaling per gene the row sums changed – restore them.
    new_libsize = imputed.sum(axis=1)
    # Guard against zero rows (should not happen, but be safe)
    zero_rows = new_libsize == 0
    if np.any(zero_rows):
        # Put a tiny count into zero rows so that division is safe
        imputed[zero_rows, 0] = eps
        new_libsize[zero_rows] = eps
    cell_factor = libsize / new_libsize
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed, cell_factor, axis=0
    )

    # ------------------------------------------------------------------ #
    # 12) Final safety: non‑negative and correct dtype
    # ------------------------------------------------------------------ #
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
