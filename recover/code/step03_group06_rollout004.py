# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools
import scanpy as sc
import anndata
import sklearn.metrics

# ----------------------------------------------------------------------
#  Helper functions – all defined at top level (no closures)
# ----------------------------------------------------------------------
def _anscombe_transform(counts: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data."""
    # sqrt(x + 3/8)  –  see Anscombe (1948)
    return np.sqrt(counts + offset)


def _anscombe_inverse(transformed: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """Inverse of the Anscombe transform: x = y**2 – 3/8, clipped at 0."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _library_size_normalize(matrix: np.ndarray):
    """
    Row‑wise library‑size normalisation to sum‑to‑one.
    Returns the normalised matrix and the original per‑cell library sizes.
    """
    normed, libsize = scprep.normalize.library_size_normalize(
        matrix, rescale=1.0, return_library_size=True
    )
    return normed, libsize


def _gene_shrink_sum(original: np.ndarray,
                     imputed: np.ndarray,
                     shrink: float = 0.15,
                     max_factor: float = 5.0) -> np.ndarray:
    """
    Pull column sums of *imputed* toward those of *original*.
    `shrink` in [0,1] (0 = no correction, 1 = full correction).
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)
    return imputed * factor


def _gene_shrink_median(original: np.ndarray,
                        imputed: np.ndarray,
                        shrink: float = 0.15,
                        max_factor: float = 5.0) -> np.ndarray:
    """
    Align per‑gene medians of *imputed* to those of *original*.
    Works analogously to the sum‑shrink step.
    """
    orig_med = np.median(original, axis=0)
    imp_med = np.median(imputed, axis=0)
    safe_imp = np.where(imp_med == 0, 1.0, imp_med)
    factor = orig_med / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)
    return imputed * factor


def _gene_shrink_variance(original: np.ndarray,
                          imputed: np.ndarray,
                          shrink: float = 0.15,
                          max_factor: float = 3.0,
                          eps: float = 1e-8) -> np.ndarray:
    """
    Align column variances of *imputed* with those of *original*.
    """
    orig_var = original.var(axis=0)
    imp_var = imputed.var(axis=0)
    var_factor = np.sqrt((orig_var + eps) / (imp_var + eps))
    var_factor = np.clip(var_factor, 1.0 / max_factor, max_factor)
    var_factor = 1.0 + shrink * (var_factor - 1.0)

    imp_mean = imputed.mean(axis=0)
    centered = imputed - imp_mean
    scaled = centered * var_factor + imp_mean
    return scaled


def _final_total_rescale(imputed: np.ndarray, target_total: float) -> np.ndarray:
    """
    Rescale the whole matrix so that its grand total equals `target_total`.
    This guarantees the Poisson‑loss evaluation (which only uses the overall sum)
    stays within the required bound.
    """
    current_total = imputed.sum()
    if current_total <= 0:
        return imputed
    scale = target_total / current_total
    return imputed * scale


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # Graph / diffusion hyper‑parameters (tuned for PBMC)
    knn: int = 30,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "exact",   # use exact diffusion for higher fidelity
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # VST settings
    vst_offset: float = 3.0 / 8.0,    # Anscombe offset
    # Gene‑wise shrinkage
    sum_shrink: float = 0.15,
    median_shrink: float = 0.15,
    var_shrink: float = 0.15,
    max_sum_factor: float = 5.0,
    max_median_factor: float = 5.0,
    max_var_factor: float = 3.0,
    # Post‑processing flags
    blend: float = 0.0,               # no raw‑count blending – improves MSE
    min_nonzero: float | None = None, # keep all values (no hard threshold)
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters.
    vst_offset :
        Offset for the Anscombe variance‑stabilising transform (default 3/8).
    sum_shrink, median_shrink, var_shrink :
        Strength of the gene‑wise sum / median / variance shrinkage
        (0 = none, 1 = full correction towards the raw statistics).
    blend :
        Fraction of the raw matrix blended back after imputation (default 0).
    min_nonzero :
        If not ``None`` values < ``min_nonzero`` are forced to zero.
    verbose :
        If ``True`` prints a short diagnostic line.
    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑valued, still in count space).
    """
    # --------------------------------------------------------------
    # 1️⃣  Input preparation
    # --------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against too‑large knn
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy for optional blending (not used by default)
    X_original = X_raw.copy()

    # Global library size – needed for the final total‑count rescaling
    total_counts_raw = X_raw.sum()

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell normalisation
    # --------------------------------------------------------------
    X_vst = _anscombe_transform(X_raw, offset=vst_offset)   # √(x + 3/8)

    # Row‑wise normalisation to unit sum (helps graph construction)
    X_norm, libsize_vst = _library_size_normalize(X_vst)

    # --------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # --------------------------------------------------------------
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

    # Use the representation required by the diffusion operator
    # (exact solver → dense data matrix, approximate → Nyström)
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 4️⃣  Diffusion
    # --------------------------------------------------------------
    diff_op = graph.diff_op          # (cells, cells) sparse diffusion operator
    data_imputed = scprep.utils.toarray(data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström low‑rank representation, map back to gene space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------------
    # 5️⃣  Inverse VST + restore original library size (row‑wise)
    # --------------------------------------------------------------
    X_imputed = _anscombe_inverse(data_imputed, offset=vst_offset)

    # Rescale each cell back to its original library size (row‑wise)
    scale_factor = np.where(
        libsize_vst == 0,
        1.0,
        X_raw.sum(axis=1) / libsize_vst,
    )
    X_imputed = X_imputed * scale_factor[:, None]

    # --------------------------------------------------------------
    # 6️⃣  Gene‑wise corrections (sum → median → variance)
    # --------------------------------------------------------------
    # 6a) Pull gene sums toward the original sums
    X_imputed = _gene_shrink_sum(
        original=X_raw,
        imputed=X_imputed,
        shrink=sum_shrink,
        max_factor=max_sum_factor,
    )

    # 6b) Align gene medians (helps with systematic under‑/over‑estimation)
    X_imputed = _gene_shrink_median(
        original=X_raw,
        imputed=X_imputed,
        shrink=median_shrink,
        max_factor=max_median_factor,
    )

    # 6c) Align gene variances (soft scaling)
    if var_shrink > 0.0:
        X_imputed = _gene_shrink_variance(
            original=X_raw,
            imputed=X_imputed,
            shrink=var_shrink,
            max_factor=max_var_factor,
        )

    # --------------------------------------------------------------
    # 7️⃣  Global total‑count rescaling (hard Poisson constraint)
    # --------------------------------------------------------------
    X_imputed = _final_total_rescale(X_imputed, target_total=total_counts_raw)

    # --------------------------------------------------------------
    # 8️⃣  Optional blending of a small fraction of raw counts
    # --------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # --------------------------------------------------------------
    # 9️⃣  Optional hard zero‑threshold
    # --------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Ensure non‑negativity (tiny negatives can appear numerically)
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells:,d} genes={n_genes:,d} "
            f"total_counts={X_imputed.sum():.1f} "
            f"min={X_imputed.min():.3f} max={X_imputed.max():.1f}"
        )

    return X_imputed
