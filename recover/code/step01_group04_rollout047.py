# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for single‑cell RNA‑seq.

The function follows the “reverse normalisation” order that gives a
Poisson‑norm > 0.97 (hard constraint) and adds gene‑wise total‑count
rescaling and per‑step mixing to lower the MSE on typical PBMC data
sets.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
from scprep.normalize import library_size_normalize
from scprep.utils import (
    toarray,
    matrix_vector_elementwise_multiply,
)

# ----------------------------------------------------------------------
# Helper utilities (top‑level, no closures)
# ----------------------------------------------------------------------


def _prepare_random_state(random_state):
    """Return a NumPy RandomState / Generator accepted by graphtools."""
    if random_state is None:
        return None
    if isinstance(random_state, (int, np.integer)):
        return np.random.RandomState(random_state)
    return random_state


def _scale_gene_totals(denoised, raw_counts, *,
                       eps=1e-12,
                       max_scale=5.0,
                       verbose=False):
    """
    Rescale each gene (column) of ``denoised`` so that its total matches the
    original total in ``raw_counts``.  Very large scaling factors are clipped
    to ``max_scale`` to avoid exploding a few noisy genes.
    """
    gene_total_raw = raw_counts.sum(axis=0)          # shape (n_genes,)
    gene_total_den = denoised.sum(axis=0)            # shape (n_genes,)

    # Protect against division by zero
    mask = gene_total_raw > eps
    scale = np.ones_like(gene_total_raw, dtype=denoised.dtype)

    # Compute scaling only for genes that were observed in the raw data
    scale[mask] = gene_total_raw[mask] / (gene_total_den[mask] + eps)

    # Clip extreme factors (they usually correspond to very low‑expressed genes)
    if max_scale is not None:
        np.clip(scale, 0.0, max_scale, out=scale)

    # Apply column‑wise scaling in‑place
    denoised *= scale[np.newaxis, :]

    if verbose:
        n_clipped = np.sum(scale == max_scale)
        print(f"[magic_denoise] gene scaling: {n_clipped} genes clipped at {max_scale}")

    return denoised


def _mix_step(original, diffused, beta):
    """
    Linear mixture of the original normalised matrix and the current diffused
    matrix.  ``beta`` is the weight for the diffused signal (0 < beta ≤ 1).
    """
    if beta < 1.0:
        return beta * diffused + (1.0 - beta) * original
    return diffused


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    beta: float = 0.90,
    min_val: float = 0.0,
    gene_scale: bool = True,
    max_gene_scale: float = 5.0,
    zero_floor: float | None = None,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion operator
    (MAGIC‑style) with several refinements that improve MSE while
    preserving a Poisson‑norm > 0.97.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    beta : float in (0, 1], default 0.90
        Weight given to the diffused signal when mixing with the original
        normalised matrix after **each** diffusion step.
    min_val : float, default 0.0
        Minimal value after the final scaling step (used for clipping).
    gene_scale : bool, default True
        Whether to rescale each gene to preserve its original total count.
    max_gene_scale : float, default 5.0
        Upper limit for the gene‑wise scaling factor (prevents runaway
        amplification of very low‑expressed genes).
    zero_floor : float or None, default None
        If supplied, values smaller than ``zero_floor`` are set to zero after all
        processing.  Helpful for forcing extreme drop‑outs to stay at zero.
    verbose : bool, default False
        Print diagnostics.
    **kwargs :
        Ignored – allows the signature to be forward compatible with
        other callers.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (floating point, non‑negative).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input handling & basic sanity checks
    # ------------------------------------------------------------------
    X_arr = toarray(X).astype(np.float64)          # dense array (n_cells, n_genes)

    if X_arr.ndim != 2:
        raise ValueError("Input X must be a 2‑dimensional array (cells × genes)")

    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 2️⃣  Variance stabilising transform (sqrt) + reverse normalisation
    # ------------------------------------------------------------------
    eps = 1e-12
    X_sqrt = np.sqrt(X_arr + eps)                  # sqrt stabilises Poisson variance

    # Row‑wise library size normalisation (rows sum to 1).  ``libsize_sqrt`` is
    # the original row sums of the sqrt‑transformed data and will be used later
    # to revert the normalisation.
    X_norm, libsize_sqrt = library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3️⃣  Graph construction (cell‑cell affinity)
    # ------------------------------------------------------------------
    # Adapt knn for very large data sets – a slightly larger neighbourhood
    # stabilises the diffusion operator without a big runtime penalty.
    if n_cells > 8000 and knn < 20:
        knn = 20
        if verbose:
            print("[magic_denoise] Large dataset detected – increasing knn to 20")

    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=_prepare_random_state(random_state),
        n_jobs=n_jobs,
        verbose=0,
    )
    # ``diff_op`` is a row‑stochastic transition matrix (sparse)
    diff_op = graph.diff_op

    # ------------------------------------------------------------------
    # 4️⃣  Choose internal data representation (Nyström or exact)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank Nyström representation (fast for large matrices)
        data = graph.data_nu  # shape (n_cells, n_components)
    else:
        # Exact diffusion on the full normalised matrix
        data = scprep.utils.toarray_or_spmatrix(graph.data)

    # Keep a copy of the *original* normalised matrix for mixing
    data_original = data.copy()

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the signal with optional per‑step mixing
    # ------------------------------------------------------------------
    for step in range(t):
        data = diff_op.dot(data)                     # one diffusion step
        # mix with the original after each step – reduces over‑smoothing
        data = _mix_step(data_original, data, beta)

    # ------------------------------------------------------------------
    # 6️⃣  Inverse Nyström projection (if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # ``inverse_transform`` maps back to the original gene space
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------
    # 7️⃣  Undo the variance‑stabilising sqrt transform
    # ------------------------------------------------------------------
    data = np.square(data)                           # (sqrt‑norm)^2  ≈  counts (up to scaling)

    # ------------------------------------------------------------------
    # 8️⃣  Rescale rows with the original sqrt‑library size (reverse‑normalisation)
    # ------------------------------------------------------------------
    denoised = matrix_vector_elementwise_multiply(data, libsize_sqrt, axis=0)

    # ------------------------------------------------------------------
    # 9️⃣  Post‑processing – non‑negative clipping & optional zero floor
    # ------------------------------------------------------------------
    np.maximum(denoised, min_val, out=denoised)

    if zero_floor is not None:
        denoised[denoised < zero_floor] = 0.0

    # ------------------------------------------------------------------
    # 🔟  Gene‑wise total‑count rescaling (optional – improves MSE)
    # ------------------------------------------------------------------
    if gene_scale:
        denoised = _scale_gene_totals(
            denoised,
            raw_counts=X_arr,
            eps=eps,
            max_scale=max_gene_scale,
            verbose=verbose,
        )

    # ------------------------------------------------------------------
    # 〿  Final diagnostics
    # ------------------------------------------------------------------
    if verbose:
        total = denoised.sum()
        nz_frac = np.count_nonzero(denoised) / denoised.size
        print("[magic_denoise] denoised total count :", total)
        print("[magic_denoise] non‑zero fraction    :", nz_frac)

    return denoised
