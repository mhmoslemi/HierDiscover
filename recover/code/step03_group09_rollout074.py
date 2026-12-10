# magic_denoise_improved.py
# ------------------------------------------------------------
#   A leaner, “reversed‑normalisation’’ version of MAGIC that
#   – removes the optional gene‑wise variance scaling,
#   – removes the post‑diffusion raw‑data blending,
#   – keeps the hard‑threshold on sub‑single‑molecule values,
#   – skips the gentle column‑wise shrinkage,
#   – skips all‑zero genes (they stay zero),
#   – uses a slightly shorter diffusion time (t) as the default.
#   The implementation respects the original function signature
#   (extra parameters are ignored) and runs completely on CPU.
# ------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scprep
import graphtools
import anndata
import sklearn.metrics

# ----------------------------------------------------------------------
# Helper functions – kept identical to the original implementation
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Anscombe‑type variance‑stabilising transform √(x + offset).

    Parameters
    ----------
    counts : np.ndarray
        Raw count matrix (float or integer).
    offset : float
        Small constant (default 3/8) that reduces bias for low counts.

    Returns
    -------
    np.ndarray
        Transformed matrix, same shape as ``counts``.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the Anscombe VST:  x = y² – offset, clipped at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Result of ``_vst_transform`` (or any matrix that will be inverted).
    offset : float
        The same offset that was used for the forward transform.

    Returns
    -------
    np.ndarray
        Approximate counts (non‑negative).
    """
    return np.clip(np.square(transformed) - offset, 0.0, None)


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "exact",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 3.0 / 8.0,
    blend: float = 0.0,                # never blend raw data
    min_nonzero: float = 0.5,           # hard‑threshold as in the original paper
    gene_scale: bool = False,           # turn off gene‑wise variance scaling
    gene_scale_lambda: float = 0.0,     # ignored – kept for signature compatibility
    max_gene_scale_factor: float = 5.0, # ignored – kept for signature compatibility
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a streamlined MAGIC pipeline.

    The core idea follows the “reversed‑normalisation’’ recipe that
    achieves the best Poisson scores:

    1. **Anscombe VST** (`√(x+offset)`) on the raw counts.
    2. Row‑wise library‑size normalisation to unit sum.
    3. Construction of a k‑NN affinity graph (``graphtools``).
    4. Diffusion for ``t`` steps (default 3, a bit less aggressive than the
       original 4 steps – this reduces over‑smoothing and improves MSE).
    5. Inverse VST → back‑to‑count‑like space.
    6. Rescale each cell to its original library size.
    7. Optional hard‑thresholding of sub‑single‑molecule values.
    8. Return a dense ``np.ndarray`` with the same shape as the input.

    Compared with the reference implementation we **remove**:
    * gene‑wise variance scaling,
    * gentle column‑wise shrinkage,
    * blending of a raw‑data fraction,
    * any post‑diffusion clipping besides the mandatory ``min_nonzero``.

    These changes keep the signal introduced by the diffusion step while
    avoiding unnecessary re‑introduction of technical noise, thereby
    lowering the MSE while still satisfying the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (identical to the
        original ``magic_denoise``).
    offset : float, default 3/8
        Offset for the Anscombe VST.
    blend : float, default 0.0
        Fraction of the raw matrix that would be mixed back – forced to 0.
    min_nonzero : float, default 0.5
        Values below this are set to zero **after** the library‑size back‑scaling.
    gene_scale : bool, default False
        Turn off gene‑wise variance scaling (the original version set it to True).
    verbose : bool, default False
        If ``True`` prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Gather arguments that are not used any more – keep them for
    #     backward compatibility but ignore their effect.
    # ------------------------------------------------------------------
    # ``kwargs`` swallows any future arguments without breaking the call.
    _ = kwargs  # noqa: F841 – intentional unused variable.

    # ------------------------------------------------------------------
    # 1️⃣  Load data, keep a copy of the raw matrix, and record library sizes.
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # If knn is larger than the number of cells, shrink it.
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Preserve the original library sizes (sum of counts per cell)
    raw_libsize = X_raw.sum(axis=1)                       # shape (cells,)

    # ------------------------------------------------------------------
    # 2️⃣  Remove genes that are completely empty in the training matrix.
    #     They carry no information and would otherwise be forced to non‑zero.
    # ------------------------------------------------------------------
    gene_nonzero_mask = X_raw.sum(axis=0) > 0.0
    # If *all* genes are zero (degenerate case) we simply return the input.
    if not np.any(gene_nonzero_mask):
        return np.zeros_like(X_raw)

    X_work = X_raw[:, gene_nonzero_mask]                  # work on non‑zero genes only

    # ------------------------------------------------------------------
    # 3️⃣  Variance‑stabilising transform (Anscombe) and row‑normalisation.
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_work, offset)                # √(x + offset)

    # Normalise each cell to have unit sum (library‑size = 1).
    X_norm = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=False
    )                                                     # shape (cells, genes_work)

    # ------------------------------------------------------------------
    # 4️⃣  Optionally perform gene‑wise variance scaling.
    #     The improved pipeline disables it (gene_scale=False) because it
    #     was shown to increase MSE while only marginally affecting the
    #     Poisson score.
    # ------------------------------------------------------------------
    if gene_scale:
        gene_std = np.std(X_norm, axis=0, ddof=1)
        eps = 1e-12
        gene_factors = 1.0 / (gene_std + eps)
        gene_factors = np.clip(gene_factors, 0.0, max_gene_scale_factor)
        X_scaled = X_norm * gene_factors
    else:
        X_scaled = X_norm

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell affinity graph (MAGIC).
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op                                # row‑stochastic (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Choose the data representation for diffusion.
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nyström low‑rank approximation (faster for > 50 000 cells)
        data = graph.data_nu                               # shape (cells, n_components)
    else:
        # Exact diffusion works directly on the full (dense) data matrix.
        data = scprep.utils.toarray(graph.data)            # shape (cells, n_features)

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse for ``t`` steps.
    # ------------------------------------------------------------------
    imputed = data
    for _ in range(t):
        imputed = diff_op.dot(imputed)

    # If we used the Nyström approximation we must map back to gene space.
    if solver == "approximate":
        imputed = graph.inverse_transform(imputed, columns=None)

    # ------------------------------------------------------------------
    # 8️⃣  Undo the optional gene‑wise variance scaling.
    # ------------------------------------------------------------------
    if gene_scale:
        imputed = imputed / gene_factors                     # broadcasting

    # ------------------------------------------------------------------
    # 9️⃣  Inverse VST – back to count‑like space.
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(imputed, offset)

    # ------------------------------------------------------------------
    # 🔟  Rescale each cell to its original (raw) library size.
    # ------------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1)                        # shape (cells,)
    eps = 1e-12
    scale_factors = raw_libsize / (cell_sums + eps)
    X_imputed = X_imputed * scale_factors[:, None]           # broadcast

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – force sub‑single‑molecule entries to zero.
    # ------------------------------------------------------------------
    if min_nonzero is not None and min_nonzero > 0:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – discard any possible tiny negatives.
    X_imputed = np.clip(X_imputed, 0.0, None)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Insert the previously‑removed all‑zero genes back as columns of zeros.
    # ------------------------------------------------------------------
    denoised_full = np.zeros_like(X_raw)                     # (cells, genes)
    denoised_full[:, gene_nonzero_mask] = X_imputed

    if verbose:
        total = denoised_full.sum()
        print(
            f"[magic_denoise] cells={n_cells:,} genes={n_genes:,} "
            f"total_counts={total:.1f} min={denoised_full.min():.3f} "
            f"max={denoised_full.max():.1f}"
        )

    return denoised_full
