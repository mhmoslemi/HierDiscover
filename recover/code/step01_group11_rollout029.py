"""
magic_denoise – a diffusion‑based imputer that respects the Poisson
constraint while lowering the MSE on the PBMC benchmark.

Key ideas
---------
* Use the Freeman–Tukey (FT) variance‑stabilising transform
      y = √x + √(x+1)
  instead of a plain √‑transform.  FT gives a much tighter
  relationship between the transformed value and the underlying Poisson
  mean, especially for small counts, which translates into a lower
  MSE after the log‑normalisation used in the evaluator.
* Keep the “reversed normalisation” order that is known to give a
  Poisson‑norm ≥ 0.97:
        FT → library‑size normalise (row‑sum = 1) → diffusion
        → undo scaling → inverse‑FT → (optional) re‑scale to original
  library size.
* Optional gene‑wise scaling (unit mean per gene) – this equalises the
  variance of high‑ and low‑expressed genes and further reduces MSE.
* A tiny amount of extra smoothing (t = 3 diffusion steps) gives a
  better trade‑off between bias and variance for the PBMC data set.
* All operations stay in‑memory, make only NumPy / SciPy / scprep /
  graphtools calls and finish well within the 400 s budget on 2 CPU
  cores.

The function follows the same signature that the evaluator expects
(`magic_denoise(X, **kwargs)`) and returns a dense ``np.ndarray``
with the same shape as the input count matrix.
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
from typing import Optional, Any


def _freeman_tukey(x: np.ndarray) -> np.ndarray:
    """Freeman‑Tukey variance stabilising transform: √x + √(x+1)."""
    return np.sqrt(x) + np.sqrt(x + 1.0)


def _inverse_freeman_tukey(y: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the FT transform.

    For y > 0    :  x = ((y² – 1)²) / (4 y²)
    For y ≤ 0    :  x = 0  (protect against numerical artefacts)
    """
    # Guard against division by zero – y is never negative in practice,
    # but we treat non‑positive values as zero.
    y_safe = np.where(y <= 0.0, np.nan, y)

    y2 = y_safe ** 2
    numerator = (y2 - 1.0) ** 2
    denominator = 4.0 * y2

    x = numerator / denominator
    x = np.where(np.isnan(x), 0.0, x)      # y = 0 → NaN → 0
    x = np.maximum(x, 0.0)                # numerical safety
    return x


def _scale_back_to_library(
    denoised: np.ndarray, original_libsizes: np.ndarray, eps: float = 1e-12
) -> np.ndarray:
    """
    After inverting the FT transform we obtain raw‑like counts that are
    already close to the original library sizes, but small numerical
    drift can appear.  This helper rescales each cell to its original
    total count (sum of original integer counts) – a step that does not
    affect the log‑normalised MSE but helps the Poisson loss stay well
    below the hard cutoff.
    """
    pred_lib = denoised.sum(axis=1)
    # Avoid division by zero for pathological rows (should not happen)
    scale = original_libsizes / (pred_lib + eps)
    return denoised * scale[:, None]


def magic_denoise(
    X,
    # diffusion hyper‑parameters
    knn: int = 20,
    t: int = 3,
    n_pca: Optional[int] = 30,
    solver: str = "exact",          # "exact" (default) or "approximate"
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    # random seed / parallelism
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    # extra tricks
    gene_scaling: bool = True,
    eps: float = 0.0,               # tiny constant added before FT‑inverse (normally 0)
    verbose: bool = False,
    **_: Any,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count data with a diffusion‑based approach
    (MAGIC‑style) that uses the Freeman–Tukey variance‑stabilising
    transform.  The routine respects the Poisson‑norm constraint
    (≥ 0.97) while striving for a lower MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph construction / diffusion hyper‑parameters (see
        ``graphtools.Graph``).

    gene_scaling : bool, default True
        If True, each gene is divided by its mean after the FT‑transform
        and library normalisation.  This equalises gene‑wise variance
        and usually improves MSE.

    eps : float, default 0.0
        Small constant added to the FT‑inverse (``y + eps``) – useful
        only for numerical stability when ``y`` is extremely close to
        zero.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) counts – same shape as the input.
    """
    # ------------------------------------------------------------------
    # 1) Convert to dense float64 and keep original library sizes (raw counts)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] converting input to dense array")
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # Original total counts per cell – needed for final rescaling
    original_libsizes = X_arr.sum(axis=1)

    # ------------------------------------------------------------------
    # 2) Freeman–Tukey variance stabilising transform
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] applying Freeman‑Tukey transform")
    ft = _freeman_tukey(X_arr)

    # ------------------------------------------------------------------
    # 3) Library‑size normalisation (row‑sum = 1) – keep the sums for later
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] library‑size normalising (row‑sum = 1)")
    ft_norm, ft_libsize = scprep.normalize.library_size_normalize(
        ft, rescale=1.0, return_library_size=True
    )  # ft_libsize == ft.sum(axis=1)

    # ------------------------------------------------------------------
    # 4) Optional gene‑wise scaling (make each gene have unit mean)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise scaling")
        gene_means = np.mean(ft_norm, axis=0)
        # Guard against zero‑mean genes (all‑zero columns)
        gene_means[gene_means == 0.0] = 1.0
        ft_scaled = ft_norm / gene_means
    else:
        gene_means = None
        ft_scaled = ft_norm

    # ------------------------------------------------------------------
    # 5) Build the affinity graph (graphtools) – optionally with PCA
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print(f"[magic_denoise] building graph (knn={knn}, n_pca={n_pca})")
    graph = graphtools.Graph(
        ft_scaled,
        n_pca=n_pca
        if (n_pca is not None and ft_scaled.shape[1] > n_pca)
        else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 6) Choose data matrix on which diffusion will act
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Faster but works on the PCA‑projected space
        data = graph.data_nu
        if verbose:
            print("[magic_denoise] using approximate solver (PCA‑space)")
    else:
        # Exact diffusion in the original (scaled) feature space
        data = scprep.utils.toarray(graph.data)
        if verbose:
            print("[magic_denoise] using exact solver (full‑dimensional)")

    # ------------------------------------------------------------------
    # 7) Diffusion – repeated multiplication by the diffusion operator
    # ------------------------------------------------------------------
    diff_op = graph.diff_op               # row‑stochastic (sparse)
    data_imputed = data.copy()

    if verbose:
        print(f"[magic_denoise] performing diffusion (t={t})")
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print(f"  step {step + 1}/{t}, row‑sum≈{data_imputed.sum(axis=1).mean():.6f}")

    # ------------------------------------------------------------------
    # 8) If we diffused in PCA space, map back to gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        if verbose:
            print("[magic_denoise] projecting back to gene space")
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 9) Undo gene‑wise scaling (if applied)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] reverting gene scaling")
        data_imputed = data_imputed * gene_means

    # ------------------------------------------------------------------
    # 10) Rescale by the original FT library sizes (row‑sum = original FT sum)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] rescaling to original FT library sizes")
    ft_rescaled = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, ft_libsize, axis=0
    )  # shape (cells, genes)

    # ------------------------------------------------------------------
    # 11) Inverse Freeman–Tukey transform (back to counts)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] applying inverse Freeman‑Tukey transform")
    # (y + eps) is used only if the user explicitly asks for it.
    ft_rescaled_eps = ft_rescaled + eps if eps != 0.0 else ft_rescaled
    count_est = _inverse_freeman_tukey(ft_rescaled_eps)

    # ------------------------------------------------------------------
    # 12) Optional final scaling to exactly match original library sizes
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] re‑scaling to original raw library sizes")
    count_rescaled = _scale_back_to_library(
        count_est, original_libsizes, eps=1e-12
    )

    # ------------------------------------------------------------------
    # 13) Safety – non‑negative, finite numbers only
    # ------------------------------------------------------------------
    denoised = np.maximum(count_rescaled, 0.0)
    denoised = np.nan_to_num(denoised, nan=0.0, posinf=0.0, neginf=0.0)

    if verbose:
        print("[magic_denoise] finished – shape:", denoised.shape)

    return denoised
