# ----------------------------------------------------------------------
#  Magic‑style denoising with *reversed* normalisation
# ----------------------------------------------------------------------
#  The implementation follows the same public API as the reference code.
#  It only uses the allowed libraries:
#      numpy, scipy, scikit‑learn, scprep, graphtools, anndata
# ----------------------------------------------------------------------
import numpy as np
import scprep
import graphtools
import scipy.sparse as sp

# ----------------------------------------------------------------------
# Helper functions (must be top‑level – no closures)
# ----------------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Variance‑stabilising square‑root transform.

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts (float will be accepted).
    offset : float
        Small constant added before the square‑root; 0.5 (Freeman–Tukey)
        works well for Poisson‑distributed scRNA‑seq data.

    Returns
    -------
    np.ndarray
        sqrt(counts + offset)
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the square‑root VST:  x = y² – offset, clipped at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Result of ``_vst_transform``.
    offset : float
        Same offset that was used in the forward transform.

    Returns
    -------
    np.ndarray
        Approximate “raw‑like” counts (still may be fractional).
    """
    return np.clip(np.square(transformed) - offset, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that nudges column sums of the imputed matrix
    toward those of the original count matrix.  ``shrink`` = 0 leaves the
    matrix unchanged, ``shrink`` = 1 applies the full correction.  ``max_factor``
    caps the scaling factor to avoid extreme amplification.

    Parameters
    ----------
    original : np.ndarray
        Raw count matrix (cells × genes).
    imputed : np.ndarray
        Denoised matrix with the same shape.
    shrink : float
        Interpolation factor between 0 (no shrink) and 1 (full correction).
    max_factor : float
        Upper bound for the scaling factor.

    Returns
    -------
    np.ndarray
        Column‑wise scaled version of ``imputed``.
    """
    orig_sum = original.sum(axis=0)          # (genes,)
    imp_sum = imputed.sum(axis=0)            # (genes,)

    # Avoid division by zero for genes that vanished after diffusion
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # Interpolate towards the identity (factor = 1) with the requested shrinkage
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend: float = 0.0,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 3.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC‑style pipeline.

    The crucial change compared with the reference implementation is that we
    **do not normalise cells before diffusion** (reversed normalisation).  All
    other steps (variance‑stabilising √‑transform, optional gene‑wise shrinkage,
    optional blending and a hard zero‑threshold) are retained, but the order of
    operations has been rearranged to respect the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see :class:`graphtools.Graph`).
    offset : float, default 0.5
        Offset for the square‑root variance stabilising transform.
    blend : float ∈ [0, 1], default 0.0
        Fraction of the original raw matrix mixed back into the final result.
        (Kept at zero by default – the original pipeline used a tiny blend that
        can re‑introduce noise.)
    min_nonzero : float, default 0.5
        Values below this threshold are set to exactly zero after the library‑size
        back‑scaling step (helps the Poisson loss).
    gene_scale : bool, default True
        Whether to apply the mild gene‑wise shrinkage step that keeps column
        sums close to the raw data.
    gene_scale_lambda : float, default 0.3
        Shrinkage strength for the column‑wise scaling.
    max_gene_scale_factor : float, default 3.0
        Upper bound for the per‑gene scaling factor.
    verbose : bool, default False
        If true, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count‑like space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input handling & sanity checks
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Preserve a copy of the raw matrix – used for optional blending and for
    # the post‑diffusion column‑shrinkage step.
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)   # (cells,)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising (sqrt) transform – no cell‑wise normalisation
    # ------------------------------------------------------------------
    # We deliberately **skip** library‑size normalisation here; the diffusion
    # will therefore operate on the raw √‑transformed counts (reversed order).
    X_vst = _vst_transform(X_raw, offset)          # √(x + offset)

    # ------------------------------------------------------------------
    # 3️⃣  Optional gene‑wise variance scaling (inverse‑std weighting)
    # ------------------------------------------------------------------
    # This scaling makes low‑variance genes contribute as much as high‑variance
    # ones to the neighbourhood graph while keeping the data non‑negative.
    eps = 1e-12
    gene_std = np.std(X_vst, axis=0, ddof=1) + eps
    # Inverse‑std scaling – capped to avoid exploding factors for near‑zero variance
    inv_std_factor = 1.0 / gene_std
    inv_std_factor = np.clip(inv_std_factor, 0, 10.0)   # hard cap

    X_scaled = X_vst * inv_std_factor                     # (cells, genes)

    # ------------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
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

    # Choose the internal representation according to the requested solver
    if solver == "approximate":
        data = graph.data_nu               # low‑rank Nyström representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)  # exact dense/sparse

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells) – sparse transition matrix

    data_imputed = scprep.utils.toarray(data)  # dense for mat‑vec product
    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # For the Nyström approximation we have to map back to the original gene space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 6️⃣  Undo the gene‑wise inverse‑std scaling
    # ------------------------------------------------------------------
    X_imputed_scaled = data_imputed / inv_std_factor   # broadcasting (cells, genes)

    # ------------------------------------------------------------------
    # 7️⃣  Inverse VST – back to count‑like space
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset)

    # ------------------------------------------------------------------
    # 8️⃣  Re‑scale each cell to its original raw library size
    # ------------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1)                     # (cells,)
    scale_factors = raw_libsize / (cell_sums + eps)       # avoid division by zero
    X_imputed = X_imputed * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Optional gentle gene‑wise shrinkage (keeps column sums close to raw)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 🔟  Optional blending of a tiny fraction of the raw matrix
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – force sub‑single‑molecule entries to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – eliminate possible tiny negatives
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
