# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for scRNA‑seq counts.

The function `magic_denoise` adheres to the required signature and returns a
denoised count matrix of the same shape as the input.  It can be used as a
drop‑in replacement for the reference implementation.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import graphtools
import scprep
import scprep.normalize
import scprep.utils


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


def _diffuse(diff_op, data, t: int, verbose: bool = False) -> np.ndarray:
    """Apply the diffusion operator `t` times.

    For ≤ 5 000 cells we use an explicit matrix power, otherwise we multiply
    iteratively (both are cheap on the PBMC size range).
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


def _auto_diffusion_time(diff_op, target_eps: float = 0.01, max_t: int = 10) -> int:
    """Choose a diffusion exponent `t` such that the second eigenvalue λ₂⁽ᵗ⁾
    falls below `target_eps`.  The result is capped at `max_t` and is at least 1.
    """
    # The diffusion operator is row‑stochastic → λ₁ = 1.
    # We need λ₂ (second largest magnitude eigenvalue).
    if isinstance(diff_op, np.ndarray):
        # Dense case – compute a few eigenvalues with np.linalg.eigvals.
        # For modest cell numbers (< 8k) this is still fast.
        eigvals = np.linalg.eigvals(diff_op)
        eigvals = np.abs(eigvals)
    else:
        # Sparse case – use ARPACK to get the two largest magnitude eigenvalues.
        # `which='LM'` asks for largest magnitude.
        try:
            eigvals = spla.eigs(diff_op, k=2, which="LM", return_eigenvectors=False)
            eigvals = np.abs(eigvals)
        except Exception:  # fallback to dense if ARPACK fails
            eigvals = np.linalg.eigvals(diff_op.toarray())
            eigvals = np.abs(eigvals)

    # Sort descending. λ₁ should be ≈1.
    eigvals = np.sort(eigvals)[::-1]
    if eigvals.size < 2:
        # Trivial case – no diffusion needed.
        return 1
    lambda2 = eigvals[1]

    # Guard against pathological λ₂≈0 or λ₂≈1.
    if lambda2 <= 0.0 or np.isclose(lambda2, 1.0):
        return 1

    # Solve λ₂ᵗ < target_eps  →  t > log(target_eps) / log(λ₂)
    t_est = int(np.ceil(np.log(target_eps) / np.log(lambda2)))
    t_est = max(t_est, 1)
    return min(t_est, max_t)


def magic_denoise(
    X,
    knn: int = 40,
    t: int | None = None,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.3,
    fill_zeros: bool = True,
    small_threshold: float | None = 0.2,
    gene_scaling: bool = True,
    gene_scale_clip: float | None = 2.0,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count matrices using an enhanced diffusion‑based
    (MAGIC) pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.
        If ``t`` is ``None`` an automatic diffusion time is estimated from the
        diffusion operator’s second eigenvalue.

    mix_alpha : float in [0, 1] (default 0.3)
        When ``fill_zeros`` is ``True`` this is the mixing weight applied **only**
        to entries that are zero in the original matrix.  When ``fill_zeros``
        is ``False`` the whole matrix is mixed with the raw counts (behaviour
        of the original code).

    fill_zeros : bool (default True)
        If ``True`` keep the smoothed value for all observed (non‑zero) counts
        and fill drop‑outs with a (possibly mixed) imputed value.
        If ``False`` the whole matrix is blended with the raw data.

    small_threshold : float or None (default 0.2)
        After the final scaling, values below this are set to zero.  ``None`` disables
        the hard‑threshold.

    gene_scaling : bool (default True)
        Rescale each gene to match its original column‑sum after diffusion.
        The scaling factor is optionally clipped to keep it close to 1
        (`gene_scale_clip`).

    gene_scale_clip : float or None (default 2.0)
        If not None, clip the per‑gene scaling factor to the interval
        ``[1/gene_scale_clip, gene_scale_clip]``.  ``None`` disables clipping.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 1) Input handling – dense float64 matrix
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # Edge‑case: empty matrix
    if X_arr.size == 0:
        return X_arr

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform (Anscombe) + library‑size norm
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)

    # Normalise each cell to have unit sum (library‑size normalisation)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3) Build the neighbourhood graph (core of MAGIC)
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
        **kwargs,
    )

    diff_op = graph.diff_op

    # ------------------------------------------------------------------
    # 4) Choose diffusion time (if not supplied)
    # ------------------------------------------------------------------
    if t is None:
        t = _auto_diffusion_time(diff_op, target_eps=0.01, max_t=10)
        if verbose:
            print(f"[magic_denoise] auto‑selected diffusion time t = {t}")

    # ------------------------------------------------------------------
    # 5) Data that the diffusion operator should act on
    # ------------------------------------------------------------------
    if solver == "approximate":
        data_for_diff = graph.data_nu
    else:
        # Full‑rank data (rarely used)
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6) Diffuse the VST‑normalised data
    # ------------------------------------------------------------------
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 7) Undo the internal whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 8) Inverse Anscombe (still library‑normalised)
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------
    # 9) Restore each cell to its original VST‑library size
    # ------------------------------------------------------------------
    imputed = imputed_norm * libsize[:, None]

    # ------------------------------------------------------------------
    # 10) Optional gene‑wise marginal scaling (keeps column sums realistic)
    # ------------------------------------------------------------------
    if gene_scaling:
        orig_gene_sum = X_arr.sum(axis=0)          # raw counts per gene
        imputed_gene_sum = imputed.sum(axis=0)

        # Avoid division by zero.
        gene_scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        mask = imputed_gene_sum > 0
        gene_scale[mask] = orig_gene_sum[mask] / imputed_gene_sum[mask]

        # Clip extreme scaling if requested.
        if gene_scale_clip is not None:
            lower, upper = 1.0 / gene_scale_clip, gene_scale_clip
            gene_scale = np.clip(gene_scale, lower, upper)

        imputed = imputed * gene_scale
        # (broadcast across cells)

    # ------------------------------------------------------------------
    # 11) Fill zero entries (drop‑outs) with the smoothed values.
    # ------------------------------------------------------------------
    if fill_zeros:
        # Zero mask in the original raw matrix.
        zero_mask = X_arr == 0

        if mix_alpha > 0.0:
            # Linear blend only where the original entry is zero.
            imputed_part = imputed[zero_mask]
            raw_part = X_arr[zero_mask]          # always zero, kept for clarity
            filled = (1.0 - mix_alpha) * raw_part + mix_alpha * imputed_part
        else:
            filled = imputed[zero_mask]

        # Create the final matrix: keep original (raw) counts for observed entries,
        # replace drop‑outs with the (possibly blended) imputed values.
        denoised = X_arr.astype(np.float64).copy()
        denoised[zero_mask] = filled
    else:
        # Classic global mixing (identical to the reference implementation).
        denoised = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 12) Re‑normalise each cell to its original library size (raw counts)
    # ------------------------------------------------------------------
    orig_cell_sum = X_arr.sum(axis=1)               # raw per‑cell sums
    cur_cell_sum = denoised.sum(axis=1)

    cell_scale = np.ones_like(orig_cell_sum, dtype=np.float64)
    cell_mask = cur_cell_sum > 0
    cell_scale[cell_mask] = orig_cell_sum[cell_mask] / cur_cell_sum[cell_mask]

    denoised = denoised * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 13) Hard‑threshold very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        denoised[denoised < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 14) Final safety – non‑negative and correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(denoised, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
