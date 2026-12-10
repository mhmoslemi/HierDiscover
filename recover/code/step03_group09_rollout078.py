# magic_denoise.py
# ------------------------------------------------------------
#  Improved MAGIC‑style denoiser
#  Works on raw log‑counts, normalises only after diffusion,
#  uses gentle gene‑wise variance scaling and an optional
#  tiny raw‑count blend.  The implementation stays inside the
#  400 s/2‑CPU budget and only depends on numpy, scipy, scprep,
#  graphtools, anndata and sklearn (all already allowed).
# ------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics

# ------------------------------------------------------------------
# Helper functions (kept from the original implementation)
# ------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Anscombe–type variance‑stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the Anscombe VST:  x = y² − offset, clipped at zero."""
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Column‑wise gentle scaling that nudges gene totals of ``imputed``
    toward those of ``original``.

    Parameters
    ----------
    original, imputed : np.ndarray
        Shape (cells, genes). ``original`` should be the raw counts.
    shrink : float in [0, 1]
        0 → no scaling, 1 → full correction to match original column sums.
    max_factor : float
        Upper bound on the scaling factor to avoid exploding values.

    Returns
    -------
    np.ndarray
        The rescaled ``imputed`` matrix.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # protect against division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)   # linear interpolation toward 1

    return imputed * factor


# ------------------------------------------------------------------
#  Main denoising function
# ------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "exact",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    blend: float = 0.0,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **extra_kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced,
    **reverse‑normalisation** MAGIC pipeline.

    The workflow is:

    1. log1p‑transform the *raw* counts (no CPM normalisation yet).
    2. optional gene‑wise variance scaling (standardise each gene).
    3. build the cell‑cell graph (GraspTools) and diffuse *t* steps.
    4. undo gene scaling, invert the log1p transform.
    5. rescale each cell back to its original library size.
    6. optional gentle column‑sum shrinkage and raw‑count blending.
    7. hard‑threshold tiny entries (< ``min_nonzero``) to zero.

    The function returns a matrix in the original count space
    (float‑valued, non‑negative) that can be fed directly to the
    evaluation scripts.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see
        ``graphtools.Graph``).
    blend : float in [0, 1] (default 0.0)
        Fraction of the raw matrix that is mixed back into the final
        result – a small blend guards against over‑smoothing.
    min_nonzero : float (default 0.5)
        Values below this are set to exactly zero after the final
        library‑size back‑scaling.
    gene_scale : bool (default True)
        If True, each gene is variance‑standardised before diffusion.
    gene_scale_lambda : float (default 0.3)
        Shrink‑to‑original column‑sum strength used in
        ``_gene_shrink_scaling``.
    max_gene_scale_factor : float (default 5.0)
        Upper bound for the column‑sum shrink factor.
    verbose : bool (default False)
        If true, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 0️⃣  Parse/ignore any unexpected kwargs
    # ------------------------------------------------------------------
    # ``extra_kwargs`` is kept only to avoid “unexpected keyword” errors.
    # Users can still pass any of the supported arguments explicitly.
    _ = extra_kwargs

    # ------------------------------------------------------------------
    # 1️⃣  Load data and basic sanity checks
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # ``knn`` cannot be larger than the number of cells.
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Store the raw matrix for optional blending later.
    X_original = X_raw.copy()
    # Original per‑cell library sizes (used after diffusion).
    raw_libsize = X_raw.sum(axis=1)
    eps = 1e-12
    raw_libsize = np.where(raw_libsize == 0, eps, raw_libsize)

    # ------------------------------------------------------------------
    # 2️⃣  Log‑transform the *raw* counts (no CPM normalisation yet)
    # ------------------------------------------------------------------
    X_log = np.log1p(X_raw)                     # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Gentle gene‑wise variance scaling (optional)
    # ------------------------------------------------------------------
    if gene_scale:
        gene_std = np.std(X_log, axis=0, ddof=1) + eps
        gene_factors = 1.0 / gene_std
        # Clip extreme factors – the range [0, 5] works well in practice.
        gene_factors = np.clip(gene_factors, 0.0, max_gene_scale_factor)
        X_scaled = X_log * gene_factors
    else:
        X_scaled = X_log
        gene_factors = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell affinity graph (MAGIC)
    # ------------------------------------------------------------------
    pca_dim = n_pca if (X_scaled.shape[1] > n_pca) else None

    graph = graphtools.Graph(
        X_scaled,
        n_pca=pca_dim,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op

    # ------------------------------------------------------------------
    # 5️⃣  Choose representation for diffusion (exact vs. Nyström)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                     # low‑rank representation
    else:
        data = graph.data                         # full representation

    data = scprep.utils.toarray(data)            # ensure a dense ndarray

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse for *t* steps
    # ------------------------------------------------------------------
    for _ in range(t):
        data = diff_op.dot(data)                 # sparse × dense -> dense

    # If an approximate solution was used, map back to full gene space.
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise variance scaling
    # ------------------------------------------------------------------
    if gene_scale:
        data = data / gene_factors                # broadcasting

    # ------------------------------------------------------------------
    # 8️⃣  Inverse log‑transform → back to a *raw‑like* count matrix
    # ------------------------------------------------------------------
    X_imputed = np.expm1(data)                   # always non‑negative

    # ------------------------------------------------------------------
    # 9️⃣  Rescale each cell to its original library size
    # ------------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1)
    scale_factors = raw_libsize / (cell_sums + eps)
    X_imputed = X_imputed * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 🔟  Gentle column‑wise shrinkage (keeps gene totals realistic)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Blend a tiny fraction of the untouched raw matrix (guard
    #        against over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Hard threshold – force sub‑single‑molecule entries to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None and min_nonzero > 0.0:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – discard any tiny negatives
    # ------------------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells:,d}, genes={n_genes:,d}, "
            f"total_counts={X_imputed.sum():.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
