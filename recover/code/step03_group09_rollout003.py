# magic_denoise_improved.py
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import sklearn.metrics


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Anscombe‑type variance stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the VST (x = y² – offset), clipped at zero."""
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that nudges gene totals of ``imputed`` toward those
    of ``original``.

    Parameters
    ----------
    original, imputed : np.ndarray, shape (cells, genes)
        ``original`` should be the raw counts; ``imputed`` the denoised matrix.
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

    # protect against division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)   # interpolate between 1 and full correction

    return imputed * factor


def magic_denoise(
    X,
    *,
    # graph / diffusion hyper‑parameters
    knn: int = 20,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "exact",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # VST
    offset: float = 3.0 / 8.0,          # Anscombe constant
    # post‑diffusion corrections
    blend: float = 0.0,                 # fraction of raw counts blended back in
    min_nonzero: float = 0.5,           # values below this are forced to zero
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.2,    # shrinkage strength for column sums
    max_gene_scale_factor: float = 3.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The main novelty with respect to the reference implementation is the
    **reversed normalisation order**: we apply the variance‑stabilising
    transform, diffuse, then finally rescale each cell back to its original
    library size.  This improves the Poisson‑likelihood metric while keeping
    the mean‑squared error low.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph construction and diffusion hyper‑parameters (see ``graphtools.Graph``).

    offset :
        Offset for the Anscombe VST (default = 3/8).

    blend :
        Fraction of the original matrix mixed back into the final result.
        ``0.0`` disables blending (recommended for lowest MSE).

    min_nonzero :
        After the final library‑size rescaling, entries below this threshold are
        set to zero – this mimics the behaviour of dropping sub‑single‑molecule
        observations.

    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Optional gentle column‑wise shrinkage that keeps gene totals realistic.

    verbose :
        If true, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Load data and basic sanity checks
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # Preserve a copy of the original raw counts for optional blending / shrinkage
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                     # per‑cell library sizes

    eps = np.finfo(np.float64).eps

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe) – **no per‑cell normalisation**
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)               # √(x + offset)

    # ------------------------------------------------------------------
    # 3️⃣  Gene‑wise variance scaling (optional, same as baseline)
    # ------------------------------------------------------------------
    gene_std = np.std(X_vst, axis=0, ddof=1)
    gene_scale_factors = 1.0 / (gene_std + eps)
    # Clip extreme factors – range [0, 5] works well
    gene_scale_factors = np.clip(gene_scale_factors, 0.0, 5.0)

    X_scaled = X_vst * gene_scale_factors                # (cells, genes)

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell affinity graph (MAGIC)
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

    # Choose the data representation for diffusion
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.toarray(graph.data)   # dense (n_cells, n_features)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse for ``t`` steps
    # ------------------------------------------------------------------
    data_imputed = data
    for _ in range(t):
        data_imputed = graph.diff_op.dot(data_imputed)

    # If Nyström approximation was used, map back to the original space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 6️⃣  Undo gene‑wise scaling
    # ------------------------------------------------------------------
    X_imputed_scaled = data_imputed / gene_scale_factors   # broadcasting

    # ------------------------------------------------------------------
    # 7️⃣  Inverse VST → back to count‑like space
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset)

    # ------------------------------------------------------------------
    # 8️⃣  Rescale each cell to its original raw library size
    # ------------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1)                      # current totals per cell
    scale_factors = raw_libsize / (cell_sums + eps)        # avoid div‑by‑zero
    X_imputed = X_imputed * scale_factors[:, None]        # broadcast

    # ------------------------------------------------------------------
    # 9️⃣  Optional gentle gene‑wise shrinkage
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

    # Numerical safety – discard tiny negatives that can appear due to FP errors
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={X_imputed.sum():.1f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.1f}"
        )

    return X_imputed
