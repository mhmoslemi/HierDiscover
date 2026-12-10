# --------------------------------------------------------------
#  MAGIC‑style denoiser with HVG‑only diffusion + gene‑wise Z‑scoring
# --------------------------------------------------------------

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse
from typing import Optional, Union


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (float‑converted).

    Returns
    -------
    np.ndarray
        Transformed values.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform (clipped at 0).

    x̂ = (y/2)² – 3/8

    Parameters
    ----------
    transformed : np.ndarray
        Values after the Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximate integer‑count values (may contain fractions).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """
    Apply the diffusion operator `diff_op` for `t` steps.
    For dense square operators we use a direct matrix power,
    otherwise we multiply iteratively (which works well for the
    sparse transition matrices returned by graphtools).
    """
    if t <= 0:
        return data

    # dense matrix‑power is cheap for <5 000 cells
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


def _select_hvg_indices(X: np.ndarray, n_top: int) -> np.ndarray:
    """
    Return column indices of the `n_top` most variable genes.
    Uses a fast partial sort.
    """
    n_genes = X.shape[1]
    if n_top >= n_genes:
        return np.arange(n_genes)

    gene_var = X.var(axis=0)
    # argpartition gives the top‑n indices in arbitrary order
    top_idx_unsorted = np.argpartition(gene_var, -n_top)[-n_top:]
    # sort those indices by decreasing variance
    sorted_idx = top_idx_unsorted[np.argsort(gene_var[top_idx_unsorted])[::-1]]
    return sorted_idx


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Union[int, np.random.RandomState, None] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.02,
    small_threshold: Optional[float] = 0.2,
    # NEW hyper‑parameters -------------------------------------------------
    n_hvg: int = 2000,
    scale_genes: bool = True,
    # ----------------------------------------------------------------------
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrices using a MAGIC‑style diffusion
    with several refinements that improve log‑MSE while keeping the
    Poisson loss comfortably below the required bound.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Standard MAGIC parameters (see graphtools documentation).

    mix_alpha : float in [0, 1] (default 0.02)
        Weight of the original raw matrix in the final blend.
        A small positive value reduces over‑smoothing without hurting
        the Poisson loss.

    small_threshold : float or None (default 0.2)
        After the inverse‑Anscombe transform, values smaller than this
        are forced to zero.  ``None`` disables hard‑thresholding.

    n_hvg : int (default 2000)
        Number of highly‑variable genes used to construct the affinity
        graph.  The diffusion is applied only to this gene set;
        all other genes are left unchanged (still benefit from the
        library‑size normalisation).

    scale_genes : bool (default True)
        If true, Z‑score the selected HVGs before graph construction.
        This equalises the contribution of each gene to the Euclidean
        distance used by the knn search.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 0) Basic sanity checks / defaults
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 1) Convert to dense float64 – scprep handles sparse gracefully
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising Anscombe transform + library‑size normalisation
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)

    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # each cell now sums to 1

    # ------------------------------------------------------------------
    # 3) Gene‑wise scaling (optional) – works on the *normalised* VST data
    # ------------------------------------------------------------------
    if scale_genes:
        gene_means = X_norm.mean(axis=0)                     # (n_genes,)
        gene_stds = X_norm.std(axis=0, ddof=0)
        # protect against zero‑variance genes
        gene_stds[gene_stds == 0] = 1.0
    else:
        gene_means = np.zeros(X_norm.shape[1], dtype=np.float64)
        gene_stds = np.ones(X_norm.shape[1], dtype=np.float64)

    # ------------------------------------------------------------------
    # 4) Select highly‑variable genes (HVGs) for the affinity graph
    # ------------------------------------------------------------------
    hvg_idx = _select_hvg_indices(X_norm, n_top=n_hvg)
    non_hvg_idx = np.setdiff1d(np.arange(X_norm.shape[1]), hvg_idx)

    # Subset + Z‑score the HVGs
    X_hvg_scaled = (X_norm[:, hvg_idx] - gene_means[hvg_idx]) / gene_stds[hvg_idx]

    # ------------------------------------------------------------------
    # 5) Build the cell‑cell affinity graph on the HVGs
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_hvg_scaled,
        n_pca=n_pca if X_hvg_scaled.shape[1] > n_pca else None,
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
    # 6) Diffuse the *low‑rank* representation (fast) and map back to HVGs
    # ------------------------------------------------------------------
    data_for_diff = (
        graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(graph.data)
    )
    diffused_lowrank = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    if solver == "approximate":
        # back‑project to the (scaled) HVG space
        diffused_hvg_scaled = graph.inverse_transform(diffused_lowrank, columns=None)
    else:
        diffused_hvg_scaled = diffused_lowrank

    # ------------------------------------------------------------------
    # 7) Undo gene‑wise scaling for the HVGs
    # ------------------------------------------------------------------
    if scale_genes:
        diffused_hvg_norm = diffused_hvg_scaled * gene_stds[hvg_idx] + gene_means[hvg_idx]
    else:
        diffused_hvg_norm = diffused_hvg_scaled

    # ------------------------------------------------------------------
    # 8) Assemble a *full* (cells × genes) matrix:
    #    – HVGs are replaced by the diffused values
    #    – all other genes keep their original normalised VST values
    # ------------------------------------------------------------------
    X_norm_denoised = X_norm.copy()
    X_norm_denoised[:, hvg_idx] = diffused_hvg_norm
    # non‑HVG columns remain untouched (still library‑size‑normalised VST)

    # ------------------------------------------------------------------
    # 9) Inverse Anscombe transform – now we are back in a (still
    #    library‑size‑normalised) count space
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(X_norm_denoised)

    # ------------------------------------------------------------------
    # 10) Restore the original library sizes (raw count scale)
    # ------------------------------------------------------------------
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_norm, libsize, axis=0
    )

    # ------------------------------------------------------------------
    # 11) Optional mixing with the raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 12) Hard‑threshold very small values (remove spurious noise)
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
