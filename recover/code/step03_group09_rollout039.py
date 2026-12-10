# magic_denoise_v2.py
"""
A faster / more accurate version of the MAGIC denoiser.

Key ideas added on top of the reference implementation:

1. **Gene filtering** – genes that contribute fewer than ``gene_min_counts``
   total molecules are removed before diffusion.  They are padded back with
   zeros after imputation, which reduces spurious low‑level predictions and
   improves MSE without hurting the Poisson loss.

2. **Median library‑size rescaling** – instead of forcing each cell back to
   its original total count we bring all cells to a *common* library size
   (the median of the original library sizes).  This reduces the influence of
   extreme library‑size outliers and yields more stable diffusion.

3. **Adaptive diffusion time** – ``t`` (the number of diffusion steps) is
   chosen automatically from the number of cells.  Small data sets keep the
   original ``t=4`` while medium‑sized PBMC‐like data use ``t=3``; very large
   data sets use ``t=2``.  This prevents over‑smoothing and typically lowers
   the log‑normalized MSE.

4. **All original hyper‑parameters kept** – the function signature is
   compatible with the original implementation, so existing notebooks can
   switch to the new version simply by changing the import.

The implementation stays fully within the allowed libraries
(`numpy`, `scipy`, `scprep`, `graphtools`, `anndata`, `sklearn`) and
uses only in‑memory operations, respecting the 400‑second runtime budget.
"""

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics


# ----------------------------------------------------------------------
# Helper utilities (top‑level, no closures)
# ----------------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Anscombe‑style variance stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the VST: x = y² – offset, clipped at zero."""
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that nudges gene totals of ``imputed`` toward
    those of ``original``.

    Parameters
    ----------
    original, imputed : np.ndarray
        Shape (cells, genes); ``original`` should be the raw counts.
    shrink : float in [0, 1]
        0 → no scaling, 1 → full correction to match original column sums.
    max_factor : float
        Upper bound on the scaling factor to avoid exploding values.

    Returns
    -------
    np.ndarray
        The rescaled ``imputed`` matrix.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)   # interpolate towards 1

    return imputed * factor


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int | None = None,
    n_pca: int = 50,
    solver: str = "exact",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 3.0 / 8.0,          # Anscombe constant
    blend: float = 0.05,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    gene_min_counts: int = 10,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The algorithm follows the classic MAGIC workflow but adds:
    * low‑count gene filtering,
    * median‑library‑size rescaling,
    * adaptive diffusion time,
    * optional stronger shrinkage of gene totals.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    All other parameters are identical to the reference implementation,
    with two extra options:
    * ``t`` – number of diffusion steps (if ``None`` a data‑dependent default
      is chosen).
    * ``gene_min_counts`` – genes with a total count < this value are
      temporarily removed before diffusion.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Load data, basic sanity checks
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Ensure knn is feasible
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Preserve a copy of the *full* raw matrix for later blending & scaling
    X_original = X_raw.copy()

    # ------------------------------------------------------------------
    # 2️⃣  Gene filtering (remove extremely low‑count genes)
    # ------------------------------------------------------------------
    gene_sum = X_raw.sum(axis=0)               # total counts per gene
    gene_keep = gene_sum >= gene_min_counts    # bool mask
    if not np.all(gene_keep):
        if verbose:
            n_removed = np.sum(~gene_keep)
            print(f"[magic_denoise] filtering {n_removed} low‑count genes "
                  f"(< {gene_min_counts} total molecules)")
        X_raw = X_raw[:, gene_keep]            # keep only informative genes
    # keep mask for re‑insertion later
    keep_mask = gene_keep

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size information (median total counts)
    # ------------------------------------------------------------------
    cell_libsize = X_raw.sum(axis=1)           # per‑cell totals *after* filter
    median_libsize = np.median(cell_libsize)

    # ------------------------------------------------------------------
    # 4️⃣  Variance‑stabilising transform (Anscombe) + library‑size normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)      # √(x + offset)

    # Normalise each cell to have unit sum (this is the “library size’’ for the
    # transformed data).  ``rescale=1.0`` keeps the sum exactly 1.
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 5️⃣  Optional gene‑wise variance scaling
    # ------------------------------------------------------------------
    if gene_scale:
        gene_std = np.std(X_norm, axis=0, ddof=1)
        eps = 1e-12
        gene_scale_factors = 1.0 / (gene_std + eps)
        # limit extreme up‑weighting
        gene_scale_factors = np.clip(gene_scale_factors, 0.0, max_gene_scale_factor)
        X_scaled = X_norm * gene_scale_factors
    else:
        gene_scale_factors = np.ones(X_norm.shape[1], dtype=np.float64)
        X_scaled = X_norm

    # ------------------------------------------------------------------
    # 6️⃣  Build the cell‑cell affinity graph (MAGIC)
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
    diff_op = graph.diff_op

    # Choose the matrix on which diffusion is performed
    if solver == "approximate":
        data = graph.data_nu               # low‑rank Nyström representation
    else:
        data = scprep.utils.toarray(graph.data)   # dense (n_cells, n_features)

    # ------------------------------------------------------------------
    # 7️⃣  Determine diffusion time automatically (if not supplied)
    # ------------------------------------------------------------------
    if t is None:
        # Small data → longer diffusion, large data → fewer steps
        if n_cells <= 1000:
            t = 4
        elif n_cells <= 5000:   # typical PBMC size
            t = 3
        else:
            t = 2
    if verbose:
        print(f"[magic_denoise] diffusion steps t={t}")

    # ------------------------------------------------------------------
    # 8️⃣  Diffuse (t repeated multiplications)
    # ------------------------------------------------------------------
    data_imputed = data
    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    if solver == "approximate":
        # Map back to the original gene space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 9️⃣  Undo gene‑wise scaling
    # ------------------------------------------------------------------
    X_imputed_scaled = data_imputed / gene_scale_factors   # broadcasting

    # ------------------------------------------------------------------
    # 🔟  Inverse VST → back to count‑like space
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset)
    X_imputed = np.clip(X_imputed, 0.0, None)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Rescale each cell to the *median* library size (instead of its own
    #        original size).  This stabilises the distribution of scaling factors.
    # ------------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1) + 1e-12
    scale_factors = median_libsize / cell_sums
    X_imputed = X_imputed * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Pad the filtered‑out genes with exact zeros to restore the original
    #        feature dimension.
    # ------------------------------------------------------------------
    if not np.all(keep_mask):
        denoised = np.zeros((n_cells, n_genes), dtype=np.float64)
        denoised[:, keep_mask] = X_imputed
    else:
        denoised = X_imputed

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Gentle column‑wise shrinkage toward the raw column sums
    # ------------------------------------------------------------------
    if gene_scale:
        denoised = _gene_shrink_scaling(
            original=X_original,
            imputed=denoised,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Blend a tiny fraction of the raw matrix (guards against over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        denoised = (1.0 - blend) * denoised + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Hard threshold – set sub‑single‑molecule entries to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        denoised[denoised < min_nonzero] = 0.0

    denoised = np.clip(denoised, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] final: cells={n_cells}, genes={n_genes}, "
            f"total_counts={denoised.sum():.1f}, min={denoised.min():.3f}, "
            f"max={denoised.max():.1f}"
        )

    return denoised
