import numpy as np
import scprep
import graphtools
import scipy.sparse
import warnings

# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Variance‑stabilising square‑root transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse of the VST (x = y² – offset), clipped at zero."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.2,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that pulls column sums of ``imputed`` toward those
    of ``original``.
    """
    # Original and imputed column sums
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # Avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # Linear interpolation between 1 (no change) and the full correction factor
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.5,
    blend: float = 0.02,
    min_nonzero: float = 0.3,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.2,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters.
    offset : float, default 0.5
        Offset used in the square‑root VST.
    blend : float in [0, 1], default 0.02
        Fraction of raw counts mixed back after imputation.
    min_nonzero : float, default 0.3
        Values smaller than this are forced to zero (encourages sparsity).
    gene_scale : bool, default True
        Whether to apply a mild gene‑wise shrinkage.
    gene_scale_lambda : float, default 0.2
        Strength of the gene‑wise scaling (0 = none, 1 = full correction).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the scaling factor.
    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑valued, still in count space).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input preparation
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # safety check for very small datasets
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the original counts for optional blending
    X_original = X_raw.copy()

    # Raw library sizes (total counts per cell) – later used for rescaling
    libsize_raw = X_raw.sum(axis=1)   # shape (cells,)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)          # √(x + offset)

    # Normalise each cell to sum = 1 (helps graph construction).  The
    # function also returns the per‑cell sum before division (the VST libsize).
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # X_norm.shape == X_raw.shape

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose representation according to the solver
    if solver == "approximate":
        data = graph.data_nu               # low‑rank Nyström representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion – averaged over all intermediate steps
    # ------------------------------------------------------------------
    # We keep the original transformed data (step 0) and all intermediate
    # diffusion states up to step `t`, then average.  This yields a
    # polynomial‑filter smoother that is usually less biased than the
    # fully diffused last state.
    data_imputed = scprep.utils.toarray(data)   # (cells, embed_dim)
    accum = data_imputed.copy()                 # accumulator for averaging
    cur = data_imputed

    diff_op = graph.diff_op                     # (cells, cells) sparse

    for _ in range(t):
        cur = diff_op.dot(cur)
        accum += cur

    data_avg = accum / (t + 1)                  # average of (t+1) states

    # If the Nyström approximation was used we must map back to gene space
    if solver == "approximate":
        data_avg = graph.inverse_transform(data_avg, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse VST + restore original library size
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_avg, offset=offset)

    # Rescale from the VST‑library size back to the *raw* library size.
    # This keeps the overall count distribution realistic (important for Poisson).
    scale_factor = np.where(libsize_vst == 0, 1.0, libsize_raw / libsize_vst)
    X_imputed = X_imputed * scale_factor[:, None]

    # ------------------------------------------------------------------
    # 6️⃣  Gene‑wise shrinkage (optional)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Blend a small fraction of the raw matrix back in
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 8️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Guarantee non‑negative output
    X_imputed = np.clip(X_imputed, 0, None)

    # ------------------------------------------------------------------
    # 9️⃣  Global re‑scaling to match the original total count
    # ------------------------------------------------------------------
    # This step is *not* required for the Poisson evaluation (it rescales
    # anyway) but removes a tiny source of variance that can affect the
    # log‑normalised MSE.
    total_raw = X_raw.sum()
    total_imp = X_imputed.sum()
    if total_imp > 0 and not np.isclose(total_raw, total_imp):
        X_imputed = X_imputed * (total_raw / total_imp)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={X_imputed.sum():.1f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.1f}"
        )

    return X_imputed
