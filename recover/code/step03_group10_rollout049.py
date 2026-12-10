# ==============================================================
#  Helper functions (top‑level, no closures / lambdas)
# ==============================================================

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Variance‑stabilising Anscombe transform for Poisson‑distributed counts.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (converted to float).

    Returns
    -------
    np.ndarray
        Transformed values.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform.

    x̂ = (y/2)² – 3/8   (clipped at 0)

    Parameters
    ----------
    transformed : np.ndarray
        Values after the Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximate count‑scale values (still floating point).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """
    Apply the diffusion operator `diff_op` a total of `t` times.
    For small cell numbers we compute a dense matrix power,
    otherwise we multiply iteratively (works for sparse `diff_op`).

    Parameters
    ----------
    diff_op : np.ndarray or scipy.sparse.spmatrix
        The single‑step diffusion matrix (shape n_cells × n_cells).
    data : np.ndarray
        Data to be diffused (shape n_cells × n_features).
    t : int
        Number of diffusion steps.
    verbose : bool, default False
        Verbosity flag.

    Returns
    -------
    np.ndarray
        Diffused data (same shape as ``data``).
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
        # sparse or large: iterative multiplication
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


def _gene_scaling(imputed: np.ndarray,
                  raw_counts: np.ndarray,
                  eps: float = 1e-8,
                  clip_min: float = 0.5,
                  clip_max: float = 2.0) -> np.ndarray:
    """
    Rescale each gene so that its average *cell‑wise* proportion matches the
    original data.  This corrects a systematic bias that can be introduced by
    the non‑linear inverse Anscombe transform.

    Parameters
    ----------
    imputed : np.ndarray, shape (n_cells, n_genes)
        Denoised matrix (still on the raw‑count scale).
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        Original count matrix.
    eps : float, default 1e-8
        Small constant to avoid division by zero.
    clip_min, clip_max : float, default (0.5, 2.0)
        Clamp the scaling factors to a reasonable range so that noisy low‑
        expressed genes are not amplified arbitrarily.

    Returns
    -------
    np.ndarray
        Gene‑scaled version of ``imputed``.
    """
    # cell‑wise proportions
    raw_tot = raw_counts.sum(axis=1)
    imputed_tot = imputed.sum(axis=1)

    raw_prop = raw_counts / np.maximum(raw_tot[:, None], eps)
    imputed_prop = imputed / np.maximum(imputed_tot[:, None], eps)

    # mean proportion per gene
    raw_gene_mean = raw_prop.mean(axis=0)
    imputed_gene_mean = imputed_prop.mean(axis=0)

    factor = raw_gene_mean / np.maximum(imputed_gene_mean, eps)
    factor = np.clip(factor, clip_min, clip_max)

    return imputed * factor[None, :]


# ==============================================================
#  Main denoising routine
# ==============================================================


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    n_hvgs: int | None = 3000,
    solver: str = "approximate",   # retained for API compatibility
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.02,
    small_threshold: float | None = 0.2,
    gene_scaling: bool = True,
    scaling_clip_min: float = 0.5,
    scaling_clip_max: float = 2.0,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC‑style)
    pipeline that respects the “reversed‑normalisation” trick proven to give
    a very good Poisson‑loss while still improving log‑MSE.

    The algorithm follows these steps:

    1.  Anscombe VST → library‑size normalisation (sum = 1 per cell).
    2.  Build a k‑NN graph on highly‑variable genes (default ≈ 3 000 HVGs).
    3.  Diffuse the *full* normalised VST matrix for ``t`` steps.
    4.  Inverse Anscombe transform.
    5.  Re‑normalise each cell to sum = 1 again (the inverse transform is
        non‑linear and destroys the stochastic property).
    6.  Multiply by the **raw** library size (total UMI count per cell) to
        obtain a count‑scale matrix.
    7.  Optional per‑gene scaling to align average gene proportions with the
        original data (helps log‑MSE).
    8.  Optional mixing with the raw counts (`mix_alpha`).
    9.  Hard‑threshold tiny values (controls Poisson‑NLL).
    10. Return a non‑negative ``float64`` matrix of the same shape as ``X``.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, n_hvgs, decay, knn_max, random_state, n_jobs, verbose
        Graph‑construction and diffusion hyper‑parameters (see :mod:`graphtools`).
    mix_alpha : float in [0, 1], default 0.02
        Weight of the raw counts in the final blend.
    small_threshold : float or None, default 0.2
        Values below this after the inverse VST are set to exactly zero.
    gene_scaling : bool, default True
        Whether to apply the per‑gene proportion‑matching scaling.
    scaling_clip_min, scaling_clip_max : float, default (0.5, 2.0)
        Clip the gene‑wise scaling factors to a sensible range.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix, ready for the evaluation
        functions provided in the challenge.
    """
    # ------------------------------------------------------------------
    # 1) Convert to dense float64 (scprep.utils handles sparse inputs)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) VST (Anscombe) → library‑size normalise (row‑sum = 1)
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)

    X_norm, vst_libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # each cell now sums to 1.0, vst_libsize contains the original per‑cell
        # sums of the VST‑transformed counts (not needed later).

    # ------------------------------------------------------------------
    # 3) Choose highly‑variable genes (HVGs) – variance on the VST‑normalised data
    # ------------------------------------------------------------------
    n_cells, n_genes = X_norm.shape
    if n_hvgs is None or n_hvgs >= n_genes:
        hvgs_idx = np.arange(n_genes)
    else:
        gene_var = np.var(X_norm, axis=0)
        hvgs_idx = np.argpartition(gene_var, -n_hvgs)[-n_hvgs:]
        hvgs_idx = np.sort(hvgs_idx)

    # ------------------------------------------------------------------
    # 4) Build the affinity graph on the HVG sub‑space
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm[:, hvgs_idx],
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )
    diff_op = graph.diff_op          # (n_cells, n_cells) row‑stochastic

    # ------------------------------------------------------------------
    # 5) Diffuse the *full* normalised VST matrix
    # ------------------------------------------------------------------
    diffused_norm = _diffuse(diff_op, X_norm, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 6) Inverse Anscombe transform (still in the normalised space)
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused_norm)

    # ------------------------------------------------------------------
    # 7) Re‑normalise each cell to sum = 1 (the inverse transform broke the
    #    stochasticity of rows).  Then rescale to the **raw** library size.
    # ------------------------------------------------------------------
    row_sums = imputed_norm.sum(axis=1)
    imputed_norm = imputed_norm / np.maximum(row_sums[:, None], 1e-12)

    raw_libsize = X_arr.sum(axis=1)          # true UMI counts per cell
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_norm, raw_libsize, axis=0
    )   # shape (n_cells, n_genes)

    # ------------------------------------------------------------------
    # 8) Optional per‑gene scaling to match average gene proportions
    # ------------------------------------------------------------------
    if gene_scaling:
        imputed = _gene_scaling(
            imputed,
            X_arr,
            eps=1e-8,
            clip_min=scaling_clip_min,
            clip_max=scaling_clip_max,
        )

    # ------------------------------------------------------------------
    # 9) Blend with the raw counts (bias–variance trade‑off)
    # ------------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 10) Hard‑threshold very small values (push spurious noise to zero)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 11) Final safety – non‑negative and proper dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
