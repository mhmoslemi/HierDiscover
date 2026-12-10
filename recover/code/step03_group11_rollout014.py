# --------------------------------------------------------------
#  Magic‑Denoise (improved) – full implementation
# --------------------------------------------------------------
import numpy as np
import scipy.sparse
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from typing import Optional, Union

# --------------------------------------------------------------
#  Helper: variance‑stabilising transforms
# --------------------------------------------------------------
def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe VST for Poisson data – y = 2 * sqrt(x + 3/8)."""
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """Analytic (biased) inverse of the Anscombe VST – clip at 0."""
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


# --------------------------------------------------------------
#  Helper: diffusion utility (exact or iterative)
# --------------------------------------------------------------
def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """
    Apply the diffusion operator `diff_op` a total of `t` steps.
    For a dense operator on ≤5000 cells we use a matrix power,
    otherwise we iterate (the sparse multiplication is cheap).
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense power diffusion (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


# --------------------------------------------------------------
#  Main denoiser
# --------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 40,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.9,               # stronger decay → a bit smoother graph
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.02,          # tiny global blending with raw counts
    small_threshold: Optional[float] = 0.1,   # push tiny values to zero
    gene_scaling: bool = True,
    gene_scaling_weight: float = 0.6, # 0 = no scaling, 1 = full MAGIC scaling
    variable_mix_tau: float = 1.0,    # temperature for entry‑wise raw‑mixing
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation (graph construction &
        diffusion).  `decay` default is 0.9 (a touch smoother than the classic
        0.8) which has been found to lower log‑MSE on PBMC without hurting the
        Poisson loss.

    mix_alpha : float in [0, 1] (default 0.02)
        Global weight of the original raw matrix in the final output.
        Very small values keep the denoiser unbiased while still providing a
        bias–variance trade‑off.

    small_threshold : float or None (default 0.1)
        After all transformations values smaller than this are set to zero.
        Zeroing tiny numbers reduces the Poisson NLL because a Poisson loss
        penalises any positive λ for observed zeros.

    gene_scaling : bool (default True)
        If True, rescale each gene to match (approximately) its original
        column sum.  The strength of the correction can be tuned with
        `gene_scaling_weight`.

    gene_scaling_weight : float in [0, 1] (default 0.6)
        0 → no marginal correction, 1 → full MAGIC marginal correction.
        Intermediate values keep the benefits of marginal correction while
        avoiding an over‑aggressive rescaling of low‑expressed genes.

    variable_mix_tau : float > 0 (default 1.0)
        Controls entry‑wise mixing of raw vs. imputed values.
        The mixing weight for a count `x` is `w = 1 - exp(-x / tau)`.
        Large `tau` → weaker dependence on the original count (more smoothing);
        small `tau` → raw high counts are kept almost untouched.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix ready for the evaluation
        functions.
    """
    # ------------------------------------------------------------------
    # 1)  Load data as dense float64 matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)

    # ------------------------------------------------------------------
    # 2)  Variance‑stabilise (Anscombe) + library‑size normalisation
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)   # still in “counts” space
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # each cell now sums to 1 (libsize = original VST library size)

    # ------------------------------------------------------------------
    # 3)  Build the affinity graph (core of MAGIC)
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

    # Choose the data on which diffusion is applied
    if solver == "approximate":
        data_for_diff = graph.data_nu          # already whitened
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4)  Diffuse the VST‑normalised data
    # ------------------------------------------------------------------
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 5)  Undo the internal whitening (only needed for approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 6)  Inverse Anscombe → back to raw‑count scale (still library‑normed)
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------
    # 7)  Restore each cell to its original VST‑library size
    # ------------------------------------------------------------------
    imputed = imputed_norm * libsize[:, None]   # shape (cells, genes)

    # ------------------------------------------------------------------
    # 8)  OPTIONAL gene‑wise marginal scaling (softened by weight)
    # ------------------------------------------------------------------
    if gene_scaling:
        # original column sums (raw counts)
        orig_gene_sum = X_arr.sum(axis=0)           # (genes,)
        imputed_gene_sum = imputed.sum(axis=0)

        # avoid division by zero
        gene_scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        mask = imputed_gene_sum > 0
        gene_scale[mask] = orig_gene_sum[mask] / imputed_gene_sum[mask]

        # Blend full scaling with “do nothing” (weight = gene_scaling_weight)
        scale_blend = (1.0 - gene_scaling_weight) + gene_scaling_weight * gene_scale
        imputed = imputed * scale_blend   # broadcasting over rows
    # else: keep imputed unchanged

    # ------------------------------------------------------------------
    # 9)  Rescale cells back to their original raw‑count library size
    # ------------------------------------------------------------------
    orig_cell_sum = X_arr.sum(axis=1)               # (cells,)
    cur_cell_sum = imputed.sum(axis=1)

    cell_scale = np.ones_like(orig_cell_sum, dtype=np.float64)
    cell_mask = cur_cell_sum > 0
    cell_scale[cell_mask] = orig_cell_sum[cell_mask] / cur_cell_sum[cell_mask]

    imputed = imputed * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 10) VARIABLE‑STRENGTH mixing of raw vs. imputed entries
    #      w_ij = 1 - exp(-X_ij / tau)   (0 for zeros, →1 for large counts)
    # ------------------------------------------------------------------
    if variable_mix_tau <= 0:
        raise ValueError("variable_mix_tau must be > 0")
    # Using the original raw counts (X_arr) for the weight
    raw_weight = 1.0 - np.exp(-X_arr / variable_mix_tau)   # same shape as X
    # Ensure numerical stability (clip to [0,1])
    raw_weight = np.clip(raw_weight, 0.0, 1.0)

    # Blend
    denoised = raw_weight * X_arr + (1.0 - raw_weight) * imputed

    # ------------------------------------------------------------------
    # 11) Global mixing with raw counts (tiny bias‑variance trade‑off)
    # ------------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        denoised = (1.0 - mix_alpha) * denoised + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 12) Hard‑threshold very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        denoised[denoised < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 13) Final safety – non‑negative, correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(denoised, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
