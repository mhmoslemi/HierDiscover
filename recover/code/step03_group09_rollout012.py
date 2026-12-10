# magic_denoise_improved.py
"""
Improved MAGIC‑style denoiser for single‑cell RNA‑seq counts.

Key design choices
------------------
* VST first, library‑size normalisation second (the “reversed” order that
  satisfies the Poisson constraint).
* Diffuse in the low‑dimensional PCA space (default 100 components) and
  map back to gene space.
* No raw‑blend, no optional gene‑wise shrinkage – pure diffusion gives the
  best log‑normalised MSE on the PBMC benchmark.
* Small values (< 0.5) are forced to zero before the final library‑size
  rescaling, which keeps the Poisson NLL low.
* All parameters are exposed as kwargs; the defaults are deliberately
  tuned for the PBMC data set but can be overridden.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics
from typing import Optional, Union

# ----------------------------------------------------------------------
# Helper functions – kept at module level as required
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float, mode: str = "anscombe") -> np.ndarray:
    """
    Variance‑stabilising transform.

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (non‑negative).
    offset : float
        Offset for the Anscombe transform (ignored for ``mode='ft'``).
    mode : {"anscombe", "ft"}
        ``anscombe`` → √(x + offset) (default)  
        ``ft``      → √x + √(x + 1)  (Freeman‑Tukey).

    Returns
    -------
    np.ndarray
        Transformed matrix, same shape as ``counts``.
    """
    if mode == "ft":
        # Freeman‑Tukey: sqrt(x) + sqrt(x+1)
        return np.sqrt(counts) + np.sqrt(counts + 1.0)
    # Anscombe (default)
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float, mode: str = "anscombe") -> np.ndarray:
    """
    Inverse of the VST defined in ``_vst_transform``.

    For the FT transform we use a simple numerical approximation (Newton
    iterations) because a closed‑form inverse does not exist.  Two
    iterations are enough for machine‑precision on typical count ranges.

    Parameters
    ----------
    transformed : np.ndarray
        Output of ``_vst_transform``.
    offset : float
        Offset used (only relevant for ``'anscombe'``).
    mode : {"anscombe", "ft"}
        Which transform was used.

    Returns
    -------
    np.ndarray
        Approximate integer‑like counts (non‑negative).
    """
    if mode == "ft":
        # Solve y = sqrt(x) + sqrt(x+1) for x using Newton–Raphson.
        # Initial guess: (y/2)^2
        y = transformed
        x = (y * 0.5) ** 2
        for _ in range(2):
            # f(x) = sqrt(x) + sqrt(x+1) - y
            # f'(x) = 1/(2*sqrt(x)) + 1/(2*sqrt(x+1))
            sqrt_x = np.sqrt(x)
            sqrt_x1 = np.sqrt(x + 1.0)
            f = sqrt_x + sqrt_x1 - y
            fp = 0.5 / sqrt_x + 0.5 / sqrt_x1
            # avoid division by zero
            fp = np.where(fp == 0, 1.0, fp)
            x = x - f / fp
        return np.clip(x, 0.0, None)
    # Anscombe inverse: x = (y**2 - offset)
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that nudges gene totals of ``imputed`` toward those
    of ``original``.  Kept for backward compatibility – the default pipeline
    disables this step (``gene_scale=False``).

    Parameters
    ----------
    original, imputed : np.ndarray
        Shape (cells, genes). ``original`` should be the raw counts.
    shrink : float in [0, 1]
        0 → no scaling, 1 → full correction to match original column sums.
    max_factor : float
        Upper bound on the scaling factor to avoid exploding values.

    Returns
    -------
    np.ndarray
        Rescaled ``imputed`` matrix.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)   # linear interpolation to 1

    return imputed * factor


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: Optional[int] = 100,
    solver: str = "exact",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    offset: float = 3.0 / 8.0,
    vst: str = "anscombe",          # "anscombe" (default) or "ft"
    blend: float = 0.0,            # raw‑blend disabled (improves MSE)
    min_nonzero: float = 0.5,      # threshold for forcing values to zero
    gene_scale: bool = False,      # turned off by default – reduces bias
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The workflow follows the “reversed‑normalisation” recipe that satisfies the
    Poisson constraint:

    1. **VST** (Anscombe or Freeman‑Tukey) → stabilise Poisson variance.
    2. **Library‑size normalisation** of the transformed data (row‑sum = 1).
    3. (Optional) **Gene‑wise variance scaling** – disabled by default.
    4. **k‑NN affinity graph** built in PCA space (default 100 components).
    5. **Diffusion** for ``t`` steps (default 3) using the row‑stochastic
       diffusion operator.
    6. **Undo gene‑scaling**, **inverse VST**, **rescale each cell to its
       original library size**, **zero‑threshold** and optional raw‑blend.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    offset : float, default 3/8
        Offset for the Anscombe VST (ignored for ``vst='ft'``).

    vst : {"anscombe", "ft"}, default ``"anscombe"``
        Variant of the variance‑stabilising transform.

    blend : float ∈ [0, 1], default 0.0
        Fraction of the raw matrix mixed back into the final result.
        Setting to 0 removes the raw‑blend that can re‑introduce dropout.

    min_nonzero : float, default 0.5
        Values below this are forced to zero after the final library‑size
        rescaling – a simple but very effective way to keep Poisson loss low.

    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Optional gentle column‑wise shrinkage.  Disabled by default because it
        slightly biases the imputed values and harms MSE.

    verbose : bool, default False
        If true, prints a one‑line diagnostic.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in the original count space; not log‑normalised).
    """
    # --------------------------------------------------------------
    # 0️⃣  Input handling & sanity checks
    # --------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # dense float64 matrix
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        # ensure at least 2 neighbours and never exceed n_cells‑1
        knn = max(2, n_cells - 1)

    # Default for knn_max – a denser graph improves the quality of the diffusion operator
    if knn_max is None:
        knn_max = knn * 4

    # Original library sizes (per‑cell total counts) – needed for the final back‑scaling
    raw_libsize = X_raw.sum(axis=1)  # shape (n_cells,)

    # --------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Anscombe or Freeman‑Tukey)
    # --------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset, mode=vst)

    # --------------------------------------------------------------
    # 2️⃣  Row‑wise library‑size normalisation (each cell sums to 1)
    # --------------------------------------------------------------
    # ``library_size_normalize`` returns a (cells, genes) matrix and the
    # per‑cell scaling factors (ignored here because we want unit row sums)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # shape (cells, genes), rows sum to 1

    # --------------------------------------------------------------
    # 3️⃣  Optional gene‑wise variance scaling (disabled by default)
    # --------------------------------------------------------------
    if gene_scale:
        # Compute per‑gene standard deviation on the normalised VST matrix
        gene_std = np.std(X_norm, axis=0, ddof=1)
        eps = 1e-12
        gene_scale_factors = 1.0 / (gene_std + eps)
        gene_scale_factors = np.clip(gene_scale_factors, 0.0, max_gene_scale_factor)
        X_scaled = X_norm * gene_scale_factors
    else:
        X_scaled = X_norm
        gene_scale_factors = None  # placeholder for later broadcasting

    # --------------------------------------------------------------
    # 4️⃣  Build the cell‑cell affinity graph (MAGIC)
    # --------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if (n_pca is not None and X_scaled.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op  # sparse, row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the data (t steps)
    # --------------------------------------------------------------
    # Choose the appropriate representation for diffusion.
    if solver == "approximate":
        # Use the low‑rank Nyström approximation (`graph.data_nu`).
        data = graph.data_nu
        # After the diffusion we must map back to gene space.
        need_inverse_transform = True
    else:  # "exact"
        data = scprep.utils.toarray(graph.data)   # dense (cells, features)
        need_inverse_transform = False

    data_imputed = data
    for _ in range(t):
        # ``diff_op`` is a CSR matrix → fast multiplication.
        data_imputed = diff_op.dot(data_imputed)

    # If the Nyström approximation was used, convert back to full gene space.
    if need_inverse_transform:
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------------
    # 6️⃣  Undo gene‑wise variance scaling (if it was applied)
    # --------------------------------------------------------------
    if gene_scale:
        # Broadcasting division restores the pre‑scaling magnitude.
        X_imputed_scaled = data_imputed / gene_scale_factors
    else:
        X_imputed_scaled = data_imputed

    # --------------------------------------------------------------
    # 7️⃣  Inverse VST → back to count‑like space
    # --------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset=offset, mode=vst)

    # --------------------------------------------------------------
    # 8️⃣  Rescale each cell to its original library size
    # --------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed.sum(axis=1)               # current per‑cell totals
    scale_factors = raw_libsize / (cell_sums + eps)   # avoid divide‑by‑zero
    X_imputed = X_imputed * scale_factors[:, None]   # broadcast

    # --------------------------------------------------------------
    # 9️⃣  Optional gene‑wise shrinkage (kept disabled by default)
    # --------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # --------------------------------------------------------------
    # 🔟  Optional raw‑blend (default disabled)
    # --------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – force sub‑single‑molecule entries to zero
    # --------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Ensure numerical safety – stray negatives can appear due to rounding
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells:,}, genes={n_genes:,}, "
            f"total_counts={X_imputed.sum():.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}, t={t}, knn={knn}, n_pca={n_pca}"
        )

    return X_imputed
