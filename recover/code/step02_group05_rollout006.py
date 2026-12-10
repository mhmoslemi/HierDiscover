# --------------------------------------------------------------
#  Imports (all allowed in the competition environment)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools

# --------------------------------------------------------------
#  Helper functions – all defined at the top level (no closures)
# --------------------------------------------------------------

def _anscombe_transform(counts: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """Anscombe variance‑stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _anscombe_inverse(transformed: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """Inverse of the Anscombe transform: x = y² – offset (clipped at zero)."""
    return np.clip(np.square(transformed) - offset, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.5,
    max_factor: float = 2.0,
) -> np.ndarray:
    """
    Mild gene‑wise scaling that nudges column sums of ``imputed`` toward those of
    ``original``. ``shrink`` controls the strength (0 → no scaling, 1 → full
    correction). ``max_factor`` caps extreme corrections.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # Avoid division by zero for genes that vanished after imputation
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _adaptive_knn(n_cells: int, min_knn: int = 10, max_knn: int = 150) -> int:
    """
    Choose a sensible knn based on the dataset size.
    Uses √n heuristic, bounded by ``min_knn`` and ``max_knn``.
    """
    knn = int(np.sqrt(n_cells))
    knn = max(min_knn, knn)
    knn = min(max_knn, knn)
    return knn


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    *,
    # Graph‑construction / diffusion parameters
    knn: int | None = None,
    t: int = 5,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    metric: str = "cosine",
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    # Transform & post‑processing
    offset: float = 3.0 / 8.0,
    blend: float = 0.02,
    min_nonzero: float = 0.1,
    gene_scale: bool = True,
    gene_scale_shrink: float = 0.5,
    max_gene_scale_factor: float = 2.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, metric, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see :class:`graphtools.Graph`).
    offset : float, default 3/8
        Offset for the Anscombe sqrt‑transform.
    blend : float ∈ [0, 1], default 0.02
        Fraction of the original raw counts mixed back into the final result.
    min_nonzero : float, default 0.1
        Values below this are set to zero after the final library‑size back‑scaling.
    gene_scale : bool, default True
        Whether to apply mild gene‑wise shrinkage towards the original column sums.
    gene_scale_shrink : float, default 0.5
        Shrinkage strength for gene scaling (0 = none, 1 = full correction).
    max_gene_scale_factor : float, default 2.0
        Upper bound on the per‑gene scaling factor.
    verbose : bool, default False
        Print a short diagnostic line when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # --------------------------------------------------------------
    # 1️⃣  Basic sanity checks & conversion
    # --------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    if X_raw.ndim != 2:
        raise ValueError("Input X must be a 2‑D matrix (cells × genes).")
    n_cells, n_genes = X_raw.shape

    # Adaptive knn if not provided
    if knn is None:
        knn = _adaptive_knn(n_cells)
    else:
        knn = int(knn)

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Preserve a copy of the raw matrix for optional blending later
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)   # per‑cell library sizes
    eps = 1e-12                        # tiny constant to avoid division by zero

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe) + row normalisation
    # --------------------------------------------------------------
    X_vst = _anscombe_transform(X_raw, offset)                 # √(x + offset)

    # Row‑wise library‑size normalisation (each cell becomes a probability vector)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                          # shape (cells, genes)

    # --------------------------------------------------------------
    # 3️⃣  Gene‑wise variance normalisation  (optional)
    # --------------------------------------------------------------
    if gene_scale:
        # Scale each gene by the inverse of its std‑dev (clipped for stability)
        gene_std = np.std(X_norm, axis=0, ddof=1)
        gene_scale_factors = 1.0 / (gene_std + eps)
        gene_scale_factors = np.clip(gene_scale_factors, 0, 10.0)
        X_scaled = X_norm * gene_scale_factors
    else:
        gene_scale_factors = np.ones(n_genes, dtype=np.float64)
        X_scaled = X_norm

    # --------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC style)
    # --------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    if solver == "approximate":
        data = graph.data_nu               # low‑rank Nyström representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)  # dense or sparse

    # --------------------------------------------------------------
    # 5️⃣  Diffusion (t steps) with optional early stopping
    # --------------------------------------------------------------
    diff_op = graph.diff_op                # (cells, cells) – sparse
    data_imputed = scprep.utils.toarray(data)   # dense for mat‑vec

    prev = None
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)

        # Early‑stop if the change is negligible (helps on small PBMCs)
        if prev is not None:
            diff = np.linalg.norm(data_imputed - prev) / (np.linalg.norm(prev) + eps)
            if diff < 1e-3:
                if verbose:
                    print(f"[magic_denoise] Early stop at diffusion step {step+1} (Δ={diff:.2e})")
                break
        prev = data_imputed.copy()

    # Map back to the original feature space if we used the Nyström approximation
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------------
    # 6️⃣  Undo gene‑wise variance scaling
    # --------------------------------------------------------------
    X_imputed_scaled = data_imputed / gene_scale_factors  # broadcasting

    # --------------------------------------------------------------
    # 7️⃣  Inverse VST (back to count‑like space)
    # --------------------------------------------------------------
    X_imputed = _anscombe_inverse(X_imputed_scaled, offset)

    # --------------------------------------------------------------
    # 8️⃣  Rescale every cell to its original raw library size
    # --------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1)
    scale_factors = raw_libsize / (cell_sums + eps)
    X_imputed = X_imputed * scale_factors[:, None]

    # --------------------------------------------------------------
    # 9️⃣  Gentle gene‑wise shrinkage (keeps column sums realistic)
    # --------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_shrink,
            max_factor=max_gene_scale_factor,
        )

    # --------------------------------------------------------------
    # 🔟  Blend a small fraction of the raw matrix – guards against over‑smoothing
    # --------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Enforce a hard zero‑threshold (helps Poisson loss)
    # --------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – eliminate possible tiny negatives
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        total_counts = X_imputed.sum()
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={total_counts:.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
