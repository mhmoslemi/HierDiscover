# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Anscombe‑type variance stabilising transform √(x + offset).
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the VST: x = y² – offset, clipped at zero.
    """
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 1.0,
    max_factor: float = 2.0,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that nudges gene totals of *imputed* toward those
    of *original*.

    Parameters
    ----------
    original, imputed : np.ndarray
        Shape (cells, genes). ``original`` should be the raw counts.
    shrink : float in [0, 1]
        0 → no scaling, 1 → full correction to match original column sums.
    max_factor : float
        Upper bound on the scaling factor to avoid exploding values.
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
    # graph / diffusion hyper‑parameters
    knn: int = 30,
    t: int | None = None,               # automatically chosen if None
    n_pca: int = 80,
    solver: str = "exact",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # VST
    offset: float = 3.0 / 8.0,
    # post‑diffusion blending & thresholding
    blend: float = 0.02,
    min_nonzero: float = 1.0,
    # gene‑wise variance scaling (before graph construction)
    gene_var_scaling_shrink: float = 0.5,
    gene_var_max_factor: float = 3.0,
    # optional column‑sum shrinkage (after inverse VST)
    gene_scale: bool = True,
    gene_shrink: float = 1.0,
    gene_shrink_max_factor: float = 2.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The implementation follows the original MAGIC recipe but adds:
      * adaptive diffusion depth based on dropout,
      * milder gene‑wise variance scaling,
      * stricter column‑sum shrinkage,
      * a higher hard‑threshold (sub‑single‑molecule values → 0),
      * a smaller raw‑count blend.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    All remaining parameters are keyword‑only; see the doc‑strings above for
    details.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Load and sanity‑check the data
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # ``knn`` must be smaller than the number of cells
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # keep a copy of raw counts for optional blending / shrinkage
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)  # per‑cell library sizes

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe) and *reversed* normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)          # √(x + offset)

    # Normalise each cell to have unit sum – this is the “library size’’ for the
    # transformed data.
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                               # rows sum to 1

    # ------------------------------------------------------------------
    # 3️⃣  Gentle gene‑wise variance scaling (optional, before graph construction)
    # ------------------------------------------------------------------
    gene_std = np.std(X_norm, axis=0, ddof=1)
    eps = 1e-12

    # Raw scaling factor = 1 / σ, bounded
    raw_factor = 1.0 / (gene_std + eps)
    raw_factor = np.clip(raw_factor, 0.0, gene_var_max_factor)

    # Apply the shrinkage towards “no scaling’’
    gene_scaling_factors = 1.0 + gene_var_scaling_shrink * (raw_factor - 1.0)

    # Scale the VST‑normalised matrix column‑wise
    X_scaled = X_norm * gene_scaling_factors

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
    diff_op = graph.diff_op                     # sparse row‑stochastic matrix

    # ------------------------------------------------------------------
    # 5️⃣  Choose diffusion depth (t) adaptively if not supplied
    # ------------------------------------------------------------------
    if t is None:
        dropout = np.mean(X_raw == 0)          # global fraction of zeros
        t = 4 if dropout > 0.85 else 2

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the transformed data
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                    # Nyström low‑rank representation
    else:
        data = scprep.utils.toarray(graph.data) # (n_cells, n_features)

    data_imputed = data
    for _ in range(t):
        # ``diff_op`` is sparse → fast multiplication
        data_imputed = diff_op.dot(data_imputed)

    if solver == "approximate":
        # Project back to the original gene space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 7️⃣  Undo the gene‑wise variance scaling
    # ------------------------------------------------------------------
    X_imputed_scaled = data_imputed / gene_scaling_factors  # broadcasting

    # ------------------------------------------------------------------
    # 8️⃣  Inverse VST – back to a count‑like space
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset)

    # ------------------------------------------------------------------
    # 9️⃣  Rescale each cell to its original raw library size
    # ------------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1)
    scale_factors = raw_libsize / (cell_sums + eps)   # avoid division by zero
    X_imputed = X_imputed * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 🔟  Optional column‑wise shrinkage (keeps gene totals realistic)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_shrink,
            max_factor=gene_shrink_max_factor,
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Blend a tiny fraction of the raw matrix (guards against
    #        over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Hard threshold – force sub‑single‑molecule entries to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – discard any tiny negatives that may appear due to
    # floating‑point round‑off.
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={X_imputed.sum():.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}, diffusion_steps={t}"
        )

    return X_imputed
