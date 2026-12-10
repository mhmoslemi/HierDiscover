import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse
from typing import Optional, Union


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """Analytic inverse of the Anscombe transform.

    x̂ = (y/2)^2 - 3/8   (clipped at 0)
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """Apply the diffusion operator `t` times.

    For ≤ 5 000 cells we use an explicit matrix power, otherwise we
    multiply iteratively (both are cheap on the PBMC size range).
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
    knn_max: Optional[int] = None,
    random_state: Union[int, np.random.RandomState, None] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    # ----- new / refined hyper‑parameters -----
    low_mix_alpha: float = 0.0,
    high_mix_alpha: float = 0.04,
    apply_dynamic_mixing: bool = True,
    # ----- existing flags (kept for compatibility) -----
    mix_alpha: float = 0.02,
    small_threshold: Optional[float] = 0.2,
    gene_scaling: bool = True,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based (MAGIC)
    pipeline with several refinements that improve log‑MSE while
    satisfying the Poisson NLL constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.

    low_mix_alpha : float in [0, 1], default 0.0
        Minimum weight given to the raw counts when performing the
        dynamic gene‑wise mixing.

    high_mix_alpha : float in [0, 1], default 0.04
        Maximum weight given to the raw counts (applied to genes that are
        detected in every cell).

    apply_dynamic_mixing : bool, default True
        If True, use the detection‑rate‑driven per‑gene mixing described
        above.  If False, fall back to the original constant ``mix_alpha``
        blending.

    mix_alpha : float in [0, 1], default 0.02
        Ignored when ``apply_dynamic_mixing`` is True.  Retained for
        backward compatibility.

    small_threshold : float or None, default 0.2
        After the inverse‑Anscombe step, values below this are set to 0.
        ``None`` disables hard‑thresholding.

    gene_scaling : bool, default True
        If True, rescale each gene to match its original column‑sum
        (marginal balance).  This reduces systematic bias introduced by
        diffusion and lowers the log‑MSE.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 1) Convert the input to a dense float64 matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising (Anscombe) + library‑size normalisation
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)                     # VST‑transformed
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                     # rows sum to 1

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

    # Choose data that the diffusion operator should act on
    if solver == "approximate":
        data_for_diff = graph.data_nu          # whitened PCA space
    else:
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
    # 6) Inverse Anscombe (now back in “raw‑count” space, still library‑normed)
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------
    # 7) Restore each cell to its original VST library size
    # ------------------------------------------------------------------
    imputed = imputed_norm * libsize_vst[:, None]       # back‑scaled counts

    # ------------------------------------------------------------------
    # 8) Dynamic gene‑wise mixing of the raw counts (helps MSE)
    # ------------------------------------------------------------------
    if apply_dynamic_mixing:
        # detection rate per gene (fraction of cells with >0 raw count)
        detection = (X_arr > 0).mean(axis=0)                # shape (n_genes,)
        # linearly interpolate mixing weight between low_mix_alpha and high_mix_alpha
        mix_alpha_gene = low_mix_alpha + (high_mix_alpha - low_mix_alpha) * detection
        # enforce bounds
        mix_alpha_gene = np.clip(mix_alpha_gene, 0.0, 1.0)[None, :]   # shape (1, n_genes)
        # blend
        imputed = (1.0 - mix_alpha_gene) * imputed + mix_alpha_gene * X_arr
    else:
        # fall back to the original constant mixing
        if mix_alpha and not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 9) Optional gene‑wise marginal scaling (keeps column sums realistic)
    # ------------------------------------------------------------------
    if gene_scaling:
        orig_gene_sum = X_arr.sum(axis=0)                # raw‑count column sums
        imputed_gene_sum = imputed.sum(axis=0)

        # avoid division by zero – leave genes with zero imputed sum unchanged
        gene_scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        mask = imputed_gene_sum > 0
        gene_scale[mask] = orig_gene_sum[mask] / imputed_gene_sum[mask]

        imputed = imputed * gene_scale                      # broadcast (cells × genes)

    # ------------------------------------------------------------------
    # 10) Re‑normalise each cell to its original library size (raw counts)
    # ------------------------------------------------------------------
    orig_cell_sum = X_arr.sum(axis=1)                     # shape (n_cells,)
    cur_cell_sum = imputed.sum(axis=1)

    cell_scale = np.ones_like(orig_cell_sum, dtype=np.float64)
    cell_mask = cur_cell_sum > 0
    cell_scale[cell_mask] = orig_cell_sum[cell_mask] / cur_cell_sum[cell_mask]

    imputed = imputed * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 11) Hard‑threshold very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 12) Final safety – non‑negative and correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
