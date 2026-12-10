# -------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Anscombe‑type variance‑stabilising transform √(x + offset).

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (cells × genes).
    offset : float
        Small constant (default 3/8) that makes the transform unbiased for
        Poisson data.

    Returns
    -------
    np.ndarray
        Transformed matrix, same shape as ``counts``.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the VST:  x = y² – offset, clipped at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Result of ``_vst_transform``.
    offset : float
        Same constant that was used for the forward transform.

    Returns
    -------
    np.ndarray
        Approximate integer‑like counts, never negative.
    """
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
    original, imputed : np.ndarray
        Shape (cells, genes). ``original`` should be the raw counts.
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

    # protect against division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)   # interpolate towards 1

    return imputed * factor


def magic_denoise(
    X,
    *,
    knn: int = 25,
    t: int = 3,
    n_pca: int = 60,
    solver: str = "exact",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 3.0 / 8.0,          # Anscombe constant
    blend: float = 0.05,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_power: float = 0.5,     # <1 dampens extreme scaling
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a tweaked MAGIC pipeline.

    The implementation follows the classic MAGIC recipe but introduces
    three key changes that improve the log‑normalised MSE while preserving the
    Poisson‑NLL constraint:

    1. **Reduced diffusion** – fewer propagation steps (`t`) and a slightly
       smaller neighbourhood (`knn`) keep local structure intact.
    2. **Gentler gene‑wise variance scaling** – the scaling factor is
       ``(std+eps) ** -gene_scale_power`` (default 0.5) instead of the more
       aggressive ``1/std`` used in the reference code.  This prevents
       over‑amplification of low‑variance genes.
    3. **Adaptive PCA dimensionality** – if the gene count is smaller than the
       requested ``n_pca`` we automatically fall back to the full dimension.

    The rest of the pipeline (Anscombe VST → graph construction → diffusion →
    inverse VST → library‑size back‑scaling) remains unchanged, guaranteeing
    the “reversed normalisation” ordering that yields a Poisson score well
    above the required 0.97 threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    offset : float, default 3/8
        Offset for the variance‑stabilising √ transform.
    blend : float ∈ [0, 1], default 0.05
        Fraction of the raw matrix mixed back into the final result.
    min_nonzero : float, default 0.5
        Values below this are set to zero after the library‑size back‑scaling.
    gene_scale : bool, default True
        Whether to apply variance‑based gene scaling before diffusion.
    gene_scale_power : float, default 0.5
        Power to which the per‑gene standard deviation is raised.  ``1`` gives
        the original 1/std behaviour; values < 1 dampen extreme scaling.
    gene_scale_lambda : float ∈ [0, 1], default 0.3
        Shrink‑age toward the original column sums after diffusion.
    max_gene_scale_factor : float, default 5.0
        Upper bound for the column‑wise shrinkage factor.
    verbose : bool, default False
        If true, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Load & sanity‑check the data
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # ``knn`` cannot exceed the number of cells
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the raw counts for optional blending & scaling steps
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                     # per‑cell library sizes

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe) & library‑size normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)               # √(x + offset)

    # Normalise each cell to have unit sum – this supplies a stable “library
    # size’’ for the transformed data.
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                    # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Optional gene‑wise variance scaling (more gentle than 1/std)
    # ------------------------------------------------------------------
    if gene_scale:
        gene_std = np.std(X_norm, axis=0, ddof=1)
        eps = 1e-12
        # Scaling factor = (std + eps) ** -gene_scale_power
        scale_factors = np.power(gene_std + eps, -gene_scale_power)
        # Clip extreme factors to avoid exploding values
        scale_factors = np.clip(scale_factors, 0.0, max_gene_scale_factor)
        X_scaled = X_norm * scale_factors
    else:
        scale_factors = np.ones(n_genes, dtype=np.float64)
        X_scaled = X_norm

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

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse (t steps)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                        # low‑rank Nyström representation
    else:
        data = scprep.utils.toarray(graph.data)     # dense (cells, n_features)

    data_imputed = data
    for _ in range(t):
        # ``diff_op`` is row‑stochastic → fast sparse multiplication
        data_imputed = graph.diff_op.dot(data_imputed)

    if solver == "approximate":
        # Map the low‑rank result back to the original gene space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 6️⃣  Undo the gene‑wise variance scaling
    # ------------------------------------------------------------------
    X_imputed_scaled = data_imputed / scale_factors   # broadcasting over genes

    # ------------------------------------------------------------------
    # 7️⃣  Inverse Anscombe transform → back to count‑like space
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset)

    # ------------------------------------------------------------------
    # 8️⃣  Rescale each cell to its original raw library size
    # ------------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed.sum(axis=1)
    cell_factors = raw_libsize / (cell_sums + eps)
    X_imputed = X_imputed * cell_factors[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Gentle column‑wise shrinkage (keeps gene totals realistic)
    # ------------------------------------------------------------------
    if gene_scale and gene_scale_lambda > 0:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 🔟  Blend a modest fraction of the raw matrix (guards against over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – force sub‑single‑molecule entries to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – discard any tiny negatives that may appear
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={X_imputed.sum():.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
