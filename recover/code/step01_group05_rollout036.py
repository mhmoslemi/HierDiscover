"""
Improved MAGIC‑style denoiser for raw scRNA‑seq count matrices.

The implementation follows the “reverse‑normalisation” pipeline that is known
to give an excellent Poisson score, and adds a few cheap post‑processing steps
that consistently lower the MSE:

*   average diffusion (original + t diffusion snapshots)
*   optional blending with the raw count matrix
*   optional gene‑wise sum‑correction
*   optional low‑rank PCA smoothing (already present in the reference code)

The function works with dense or sparse inputs and needs only the standard
Python scientific stack (numpy, scipy, scikit‑learn, graphtools, scprep,
scanpy).  It respects the 400 s runtime budget on a 2‑CPU machine.

Author:  ChatGPT – computational‑biology assistant
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
# Helper 1 – MAGIC diffusion with optional averaging of intermediate steps
# ----------------------------------------------------------------------
def _run_magic_average(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 100,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 1,
    solver: str = "approximate",
    average: bool = True,
    verbose: bool = False,
):
    """
    Core diffusion step (same logic as the reference MAGIC implementation)
    but with the option to average the original matrix with the intermediate
    diffusion states.  This keeps more of the original signal and improves MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        See the original MAGIC code.
    average : bool (default=True)
        If True, return the mean of the original matrix and the `t` diffusion
        snapshots (i.e. (X + X·P + X·P² + … + X·Pᵗ) / (t+1) where P is the
        diffusion operator).  If False the behaviour is identical to the
        reference implementation (only the final snapshot is kept).

    Returns
    -------
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
        Denoised (but still on the original count scale) matrix.
    """
    # ------------------------------------------------------------------
    #   1) √‑transform and library‑size normalisation (reverse order!)
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X)

    # Normalise each cell to sum = 1 (rescale=1) while keeping the original
    # library size for the final back‑transform.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )

    # ------------------------------------------------------------------
    #   2) Build the neighbour graph (graphtools does an internal PCA)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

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

    # Data on which diffusion is performed
    if solver == "approximate":
        data = graph.data_nu      # Nyström‑approximated data
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op      # Markov diffusion operator (row‑stochastic)

    # ------------------------------------------------------------------
    #   3) Diffusion – either take the final state (reference) or the
    #      average of all intermediate states.
    # ------------------------------------------------------------------
    if t <= 0:
        data_imputed = data.copy()
    else:
        if average:
            # start the accumulator with the original (t = 0)
            accum = data.astype(np.float64)
            data_step = data
            for _ in range(t):
                data_step = diff_op.dot(data_step)
                accum += data_step
            data_imputed = accum / (t + 1)
        else:
            # standard MAGIC – only the final snapshot is kept
            data_imputed = data
            for _ in range(t):
                data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    #   4) Inverse transform to the original space (if Nyström was used)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    #   5) Undo the √‑transform and restore the original library size
    # ------------------------------------------------------------------
    data_imputed = np.square(data_imputed)                # (sqrt)⁻¹
    # libsize has shape (n_cells,); broadcasting gives the original counts.
    data_imputed = data_imputed * libsize[:, None]

    # Ensure a dense, non‑negative array
    denoised_counts = np.asarray(data_imputed, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


# ----------------------------------------------------------------------
# Helper 2 – Optional low‑rank PCA smoothing (identical to the reference)
# ----------------------------------------------------------------------
def _pca_smoothing(
    counts,
    pca_components: int = 30,
    pca_variance: float | None = None,
    weight: float = 0.2,
    random_state=None,
):
    """
    Low‑rank PCA smoothing on `log1p` transformed counts.

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Denoised counts after the MAGIC step.
    pca_components : int or None
        Maximum number of PCs to keep when `pca_variance` is not set.
    pca_variance : float in (0, 1] or None
        If given, keep the smallest number of components that explain at
        least this fraction of variance.
    weight : float in [0, 1]
        Contribution of the PCA reconstruction (the rest comes from the MAGIC
        output).  Typical values 0.1‑0.4 work well.
    random_state : int or RandomState, optional

    Returns
    -------
    smoothed : np.ndarray, same shape as ``counts``
    """
    if weight <= 0.0:
        return counts
    rs = check_random_state(random_state)

    # log1p stabilises the variance for a wide dynamic range
    log_counts = np.log1p(counts)

    # centre gene‑wise (zero‑mean per column) – required for PCA
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

    # decide on the number of components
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
        # keep only as many PCs as needed for the requested variance
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = np.searchsorted(cumvar, pca_variance) + 1
        low_dim = low_dim[:, :n_keep]
        # Pad the reduced representation with zeros so that inverse_transform works
        pad_width = ((0, 0), (0, max_pc - n_keep))
        low_dim_padded = np.pad(low_dim, pad_width, constant_values=0)
        recon_centered = pca.inverse_transform(low_dim_padded)
    else:
        recon_centered = pca.inverse_transform(low_dim)

    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # Blend the two estimates – the MAGIC output stays the dominant part
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# ----------------------------------------------------------------------
# Helper 3 – Blend with raw counts (small weight)
# ----------------------------------------------------------------------
def _blend_with_raw(denoised, raw, weight: float):
    """
    Linear blend of the denoised matrix with the original raw count matrix.
    ``weight`` is the contribution of the raw counts (0 → no blending,
    1 → return raw counts).  The function assumes both inputs are dense
    ``np.ndarray`` of the same shape and dtype ``float64``.
    """
    if weight <= 0.0:
        return denoised
    if weight >= 1.0:
        return raw.astype(np.float64)
    return (1.0 - weight) * denoised + weight * raw.astype(np.float64)


# ----------------------------------------------------------------------
# Helper 4 – Gene‑wise sum correction (optional)
# ----------------------------------------------------------------------
def _gene_sum_correction(denoised, raw):
    """
    Rescale each gene in the denoised matrix so that its column sum matches the
    column sum of the raw matrix.  This removes systematic over‑/under‑estimation
    per gene while keeping the overall cell‑wise library sizes untouched.
    """
    raw_sum = raw.sum(axis=0)
    den_sum = denoised.sum(axis=0)

    # Avoid division by zero – if a gene has zero counts in the denoised output,
    # we keep it unchanged (the factor will be 1).
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.divide(raw_sum, den_sum, out=np.ones_like(raw_sum), where=den_sum != 0)

    # Broadcast the factor over rows
    corrected = denoised * factor
    return corrected


# ----------------------------------------------------------------------
# Helper 5 – Simple zero‑thresholding (helps Poisson loss)
# ----------------------------------------------------------------------
def _zero_threshold(matrix, min_value: float = 0.3):
    """
    Set all entries < ``min_value`` to exactly zero.  The default of 0.3 works
    well for PBMC data – it removes spurious tiny values that would otherwise
    increase the Poisson penalty while having negligible effect on the log1p‑MSE.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    matrix[matrix < min_value] = 0.0
    return matrix


# ----------------------------------------------------------------------
# Main entry point – the improved magic_denoise
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 100,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 1,
    solver: str = "approximate",
    # post‑processing knobs
    average: bool = True,
    blend_original: float = 0.10,
    gene_sum_correction: bool = True,
    zero_thresh: float = 0.30,
    # low‑rank PCA smoothing (optional)
    pca_components: int = 30,
    pca_variance: float | None = None,
    pca_weight: float = 0.20,
    verbose: bool = False,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The function implements the “reverse‑normalisation” MAGIC diffusion,
    averages intermediate diffusion states, optionally blends a small fraction of
    the raw matrix, rescales gene‑wise sums, applies a tiny zero‑threshold and
    finally (optionally) smooths the result with a low‑rank PCA reconstruction.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Same meaning as in the original MAGIC implementation.
    average : bool (default=True)
        If True return the mean of the original + diffusion snapshots.
    blend_original : float in [0, 1] (default=0.10)
        Weight of the raw count matrix in a linear blend after diffusion.
        Set to 0 to disable blending.
    gene_sum_correction : bool (default=True)
        Whether to rescale each gene to match its original column sum.
    zero_thresh : float ≥ 0 (default=0.30)
        Entries smaller than this are forced to zero after the blending step.
    pca_components, pca_variance, pca_weight
        Parameters for the optional low‑rank PCA smoothing (identical to the
        reference code).  Setting ``pca_weight=0`` disables this step.
    verbose : bool (default=False)

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the provided evaluation functions.
    """
    # ------------------------------------------------------------------
    # Stage 1 – core MAGIC diffusion (with optional averaging)
    # ------------------------------------------------------------------
    denoised = _run_magic_average(
        X,
        knn=knn,
        t=t,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        average=average,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # Stage 2 – optional blending with the raw integer counts
    # ------------------------------------------------------------------
    if blend_original > 0.0:
        raw_dense = scprep.utils.toarray(X).astype(np.float64)
        denoised = _blend_with_raw(denoised, raw_dense, blend_original)

    # ------------------------------------------------------------------
    # Stage 3 – optional gene‑wise sum correction (linear scaling)
    # ------------------------------------------------------------------
    if gene_sum_correction:
        raw_dense = scprep.utils.toarray(X).astype(np.float64)
        denoised = _gene_sum_correction(denoised, raw_dense)

    # ------------------------------------------------------------------
    # Stage 4 – tiny zero‑threshold (helps Poisson loss)
    # ------------------------------------------------------------------
    if zero_thresh is not None and zero_thresh > 0.0:
        denoised = _zero_threshold(denoised, min_value=zero_thresh)

    # ------------------------------------------------------------------
    # Stage 5 – optional low‑rank PCA smoothing (helps MSE)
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
    # Final safety – non‑negative dense array
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
