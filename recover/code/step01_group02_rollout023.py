# --------------------------------------------------------------
#  helper utilities (top‑level – required by the rules)
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse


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
    Gentle gene‑wise scaling that nudges column sums of ``imputed`` toward those of ``original``.
    Parameters
    ----------
    original, imputed : (n_cells, n_genes) arrays
        Original raw counts and their imputed version.
    shrink : float ∈ [0, 1]
        Interpolation factor between *no* scaling (0) and full correction (1).
    max_factor : float
        Upper bound for the scaling factor (prevents blow‑up).
    Returns
    -------
    scaled : np.ndarray
        Column‑wise scaled version of ``imputed``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division‑by‑zero for genes that were completely dropped
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # interpolate between 1 (no change) and the raw factor
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


# --------------------------------------------------------------
#  main denoising routine
# --------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int | None = None,
    t: int = 2,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    offset: float = 0.375,
    blend: float = 0.0,
    min_nonzero: float = 1.0,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.2,
    max_gene_scale_factor: float = 5.0,
    n_top_genes: int | None = None,
    verbose: bool = False,
    **_unused_kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see docstring above.
    offset : float, default 0.375
        Offset for the Anscombe‑style variance‑stabilising transform.
    blend : float ∈ [0, 1], default 0.0
        Fraction of the original counts linearly mixed back after diffusion.
    min_nonzero : float, default 1.0
        Values smaller than this are forced to zero after library‑size rescaling.
    gene_scale, gene_scale_lambda, max_gene_scale_factor : gene‑wise shrinkage options.
    n_top_genes : int, optional
        Number of most variable genes used to construct the affinity graph.
        If ``None`` (default) a heuristic of ``min(2000, n_genes)`` is used.
    verbose : bool, default False
        Print a short diagnostics line.
    **_unused_kwargs
        Allows forward compatibility – extra keys are ignored.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space).
    """
    # ------------------------------------------------------------------
    # 1.  Load and sanity‑check the data
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    if X_raw.ndim != 2:
        raise ValueError("Input X must be a 2‑D matrix (cells × genes).")
    n_cells, n_genes = X_raw.shape

    # ------------------------------------------------------------------
    # 2.  Adaptive default hyper‑parameters
    # ------------------------------------------------------------------
    if knn is None:
        # Heuristic: sqrt(N) neighbours, bounded between 10 and 50
        knn = max(10, min(50, int(np.sqrt(n_cells))))
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    if n_top_genes is None:
        n_top_genes = min(2000, n_genes)

    # ------------------------------------------------------------------
    # 3.  Variance‑stabilising transform + library‑size normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)               # √(x + offset)

    # Normalise each cell to have unit sum (store original library size)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                    # shape (cells, genes)

    # ------------------------------------------------------------------
    # 4.  Select highly‑variable genes for graph construction
    # ------------------------------------------------------------------
    # Compute per‑gene variance on the normalised VST data
    gene_var = np.var(X_norm, axis=0)
    # Determine the indices of the top‑variable genes
    top_idx = np.argsort(gene_var)[::-1][:n_top_genes]

    # Sub‑matrix used only for neighbour‑graph construction
    X_graph = X_norm[:, top_idx]

    # ------------------------------------------------------------------
    # 5.  Build the cell‑cell affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Diffusion operator (sparse, rows sum to 1)
    diff_op = graph.diff_op  # shape (n_cells, n_cells)

    # ------------------------------------------------------------------
    # 6.  Diffuse the *full* (normalised) matrix
    # ------------------------------------------------------------------
    imputed_norm = X_norm.copy()
    if t > 1:
        for _ in range(t):
            imputed_norm = diff_op.dot(imputed_norm)
    elif t == 1:
        imputed_norm = diff_op.dot(imputed_norm)
    # t == 0 → no diffusion (returns the original normalised matrix)

    # ------------------------------------------------------------------
    # 7.  Back‑transform: library‑size rescaling → inverse VST
    # ------------------------------------------------------------------
    # Restore the original VST library size per cell
    imputed_vst = imputed_norm * libsize[:, None]

    # Inverse VST to obtain (fractional) count‑scale values
    X_imputed = _vst_inverse(imputed_vst, offset)

    # ------------------------------------------------------------------
    # 8.  Optional gene‑wise shrinkage scaling
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 9.  Optional blending with raw counts
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # ------------------------------------------------------------------
    # 10.  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Ensure non‑negativity (numerical noise may produce -1e‑12)
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        mse_dummy = "—"  # not computable here
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"knn={knn}, t={t}, top_genes={n_top_genes}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
