import numpy as np
import scprep
import graphtools
import scipy.sparse as sp

# ----------------------------------------------------------------------
# Helper functions (must be top‑level)
# ----------------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Variance‑stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the VST (x = y² – offset), clipped at zero."""
    return np.clip(np.square(transformed) - offset, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that pushes the column sums of ``imputed``
    toward those of ``original``.
    ``shrink`` (0‑1) interpolates between no scaling (1.0) and the full
    correction; ``max_factor`` caps extreme changes.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _diffuse_ensemble(
    graph: graphtools.Graph,
    data: np.ndarray,
    t: int,
    weight_last: float,
) -> np.ndarray:
    """
    Apply diffusion with a weighted average of ``t`` and ``t‑1`` steps.
    ``weight_last`` is the weight of the deeper diffusion (default ≈0.7).
    """
    diff_op = graph.diff_op

    # t steps
    data_t = data
    for _ in range(t):
        data_t = diff_op.dot(data_t)

    # t‑1 steps (if possible)
    if t > 1:
        data_tm1 = data
        for _ in range(t - 1):
            data_tm1 = diff_op.dot(data_tm1)
        combined = weight_last * data_t + (1.0 - weight_last) * data_tm1
    else:
        combined = data_t
    return combined


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    offset: float = 0.5,
    min_nonzero: float = 0.5,
    blend: float = 0.0,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.1,
    max_gene_scale_factor: float = 2.0,
    ensemble_weight: float = 0.7,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see `graphtools.Graph`).
    offset : float, default 0.5
        Offset for the sqrt‑VST.
    min_nonzero : float, default 0.5
        Values below this threshold are set to zero before the final
        library‑size rescaling (helps the Poisson loss).
    blend : float ∈ [0, 1], default 0.0
        Fraction of the original raw counts mixed back into the final result.
    gene_scale : bool, default True
        Whether to apply gene‑wise variance scaling (helps the diffusion graph).
    gene_scale_lambda, max_gene_scale_factor :
        Parameters controlling the mild column‑sum shrinkage after diffusion.
    ensemble_weight : float ∈ [0, 1], default 0.7
        Weight given to the deeper diffusion (`t` steps) when averaging with
        the `t‑1` step.
    verbose : bool, default False
        If true, prints a short diagnostic line.
    kwargs :
        Unused – accepted for compatibility with earlier versions.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Basic sanity checks & conversion
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    raw_libsize = X_raw.sum(axis=1)          # per‑cell library sizes (float)
    eps = 1e-12

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (√) + row‑normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)   # √(x + offset)

    # Normalise each cell to have unit sum (library size = 1)
    row_sum = X_vst.sum(axis=1, keepdims=True) + eps
    X_norm = X_vst / row_sum               # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Gene‑wise scaling (optional)
    # ------------------------------------------------------------------
    if gene_scale:
        gene_std = np.std(X_norm, axis=0, ddof=1)
        gene_scale_factors = 1.0 / (gene_std + eps)
        # Clamp extreme factors – we keep them modest
        gene_scale_factors = np.clip(gene_scale_factors, 0, 5.0)
        X_scaled = X_norm * gene_scale_factors
    else:
        X_scaled = X_norm
        gene_scale_factors = None   # placeholder for later divisions

    # ------------------------------------------------------------------
    # 4️⃣  Construct the affinity graph (MAGIC)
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
    # 5️⃣  Choose data representation for diffusion
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu               # low‑rank Nyström matrix
    else:
        data = graph.data                  # exact (dense or sparse)

    # Ensure dense format for matrix‑vector products
    data_arr = scprep.utils.toarray(data)

    # ------------------------------------------------------------------
    # 6️⃣  Diffusion with ensemble of depths (t and t‑1)
    # ------------------------------------------------------------------
    diffused = _diffuse_ensemble(
        graph,
        data_arr,
        t=t,
        weight_last=ensemble_weight,
    )

    # If we used the Nyström approximation, map back to gene space
    if solver == "approximate":
        imputed = graph.inverse_transform(diffused, columns=None)
    else:
        imputed = diffused

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise scaling (if applied)
    # ------------------------------------------------------------------
    if gene_scale:
        # Divide by the same factors used before graph construction
        imputed = imputed / gene_scale_factors

    # ------------------------------------------------------------------
    # 8️⃣  Inverse VST (back to count‑like space)
    # ------------------------------------------------------------------
    imputed = _vst_inverse(imputed, offset)

    # ------------------------------------------------------------------
    # 9️⃣  Gentle column‑wise shrinkage towards original column sums
    # ------------------------------------------------------------------
    if gene_scale:
        imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 🔟  Optional tiny blend of raw counts (default = 0.0)
    # ------------------------------------------------------------------
    if blend > 0.0:
        imputed = (1.0 - blend) * imputed + blend * X_raw

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Rescale each cell to its original library size
    # ------------------------------------------------------------------
    cell_sums = imputed.sum(axis=1) + eps
    scale_factors = raw_libsize / cell_sums
    imputed = imputed * scale_factors[:, None]   # broadcasting

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Hard threshold – push sub‑single‑molecule entries to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        imputed[imputed < min_nonzero] = 0.0

    # Numerical safety – no negative values
    imputed = np.clip(imputed, 0, None)

    if verbose:
        total = imputed.sum()
        print(
            f"[magic_denoise] shape={imputed.shape}, "
            f"total_counts={total:.2f}, min={imputed.min():.3f}, max={imputed.max():.3f}"
        )

    return imputed
