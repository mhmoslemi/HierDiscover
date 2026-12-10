# -------------------------------------------------------------
#  Imports (allowed libraries only)
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
import scprep
import graphtools
import scanpy as sc
import anndata

# -------------------------------------------------------------
#  Helper functions – keep them at module level
# -------------------------------------------------------------
def _anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data."""
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def _anscombe_inverse(transformed: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform."""
    return np.clip((transformed / 2.0) ** 2 - 3.0 / 8.0, 0.0, None)


def _sqrt_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Simple √‑transform used for backward compatibility."""
    return np.sqrt(counts + offset)


def _sqrt_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the √‑transform."""
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Mild column‑wise scaling that moves the imputed column sums toward the
    raw column sums.

    Parameters
    ----------
    original, imputed : np.ndarray, shape (cells, genes)
        Raw counts and denoised matrix.
    shrink : float ∈ [0, 1]
        0 → no scaling, 1 → full correction.
    max_factor : float
        Upper bound for any scaling factor (prevents blow‑ups).

    Returns
    -------
    np.ndarray
        Scaled version of ``imputed``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # Avoid division‑by‑zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _low_rank_smoothing(
    X: np.ndarray,
    n_components: int,
    random_state: int | np.random.RandomState | None = None,
) -> np.ndarray:
    """Truncated‑SVD low‑rank reconstruction (keeps matrix non‑negative)."""
    if n_components <= 0 or n_components >= min(X.shape):
        return X
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        n_iter=7,
        random_state=random_state,
    )
    reduced = svd.fit_transform(X)
    X_rec = svd.inverse_transform(reduced)
    return np.clip(X_rec, 0.0, None)


# -------------------------------------------------------------
#  Main denoising routine (improved)
# -------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "exact",          # "exact" or "approximate"
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    reverse_norm: bool = True,      # perform library‑size normalisation BEFORE log1p
    target_sum: float = 10000.0,    # target total per cell for the normalisation step
    transform: str = "log1p",       # only used when reverse_norm=False
    offset: float = 0.5,            # used with sqrt transform (fallback)
    scale_power: float = 1.0,       # power on 1/std gene scaling (≥1 = stronger)
    blend: float = 0.02,            # fraction of raw matrix mixed back in
    min_nonzero: float = 0.5,       # cut‑off for very small imputed values
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.4,
    max_gene_scale_factor: float = 2.0,
    low_rank: bool = True,
    low_rank_components: int = 50,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.
    The routine follows the "reversed‑normalisation" strategy that
    (i) normalises raw counts to a fixed library size,
    (ii) applies a simple log1p VST,
    (iii) builds a diffusion graph on the variance‑scaled data,
    (iv) diffuses, (v) inverts the log1p transform and rescales back to the
        original library sizes, and finally (vi) performs optional low‑rank
        smoothing, column‑shrinking and raw‑count blending.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI (or read) counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters.
    reverse_norm : bool, default True
        If True, normalise raw counts first and use a log1p VST; otherwise the
        classic Anscombe‑transform pipeline is used.
    target_sum : float, default 10000.0
        Library size to which raw counts are normalised when ``reverse_norm`` is
        True (mirrors Scanpy’s ``normalize_total`` default).
    transform : {"anscombe", "sqrt", "log1p"}
        VST to use when ``reverse_norm`` is False.
    offset : float
        Offset for the √‑transform (ignored unless ``transform=="sqrt"``).
    scale_power : float ≥ 0
        Exponent applied to the inverse‑standard‑deviation gene scaling.
        ``1.0`` corresponds to full inverse‑std weighting; values <1 soften it.
    blend : float ∈ [0, 1]
        Fraction of the raw matrix mixed back into the final result.
    min_nonzero : float
        Values below this threshold are set to zero (helps Poisson loss).
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gentle column‑wise shrinkage after diffusion.
    low_rank, low_rank_components :
        Optional Truncated‑SVD smoothing after diffusion.
    verbose : bool, default False
        Print a short diagnostic line when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count‑space, not log‑normalised).
    """
    # -----------------------------------------------------------------
    # 1️⃣ Input handling
    # -----------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # dense float matrix
    n_cells, n_genes = X_raw.shape

    # Guard against pathological knn values
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the raw matrix for later blending / shrinkage
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)   # per‑cell library sizes (sum of counts)

    eps = 1e-12   # numerical stability constant

    # -----------------------------------------------------------------
    # 2️⃣ Normalisation + variance‑stabilising transform (VST)
    # -----------------------------------------------------------------
    if reverse_norm:
        # a) Library‑size normalise to a fixed total (target_sum)
        X_norm, _ = scprep.normalize.library_size_normalize(
            X_raw, target_sum=target_sum, return_library_size=True
        )
        # b) Log1p transform (simple VST)
        X_vst = np.log1p(X_norm)
    else:
        # Classic VST path (kept for backward compatibility)
        if transform == "anscombe":
            X_vst = _anscombe_transform(X_raw)
        elif transform == "sqrt":
            X_vst = _sqrt_transform(X_raw, offset)
        elif transform == "log1p":
            # log1p after a light library‑size normalisation
            X_norm, _ = scprep.normalize.library_size_normalize(
                X_raw, target_sum=target_sum, return_library_size=True
            )
            X_vst = np.log1p(X_norm)
        else:
            raise ValueError(f"Unsupported transform='{transform}'")

        # After VST we still bring each cell to a unit sum so the graph works in
        # a probability‑like space.
        X_vst, _ = scprep.normalize.library_size_normalize(
            X_vst, target_sum=1.0, return_library_size=True
        )

    # -----------------------------------------------------------------
    # 3️⃣ Gene‑wise inverse‑std scaling (softened by ``scale_power``)
    # -----------------------------------------------------------------
    gene_std = np.std(X_vst, axis=0, ddof=1)
    gene_scale_factors = (1.0 / (gene_std + eps)) ** scale_power
    # Clip to avoid pathological up‑weighting of extremely low‑variance genes
    gene_scale_factors = np.clip(gene_scale_factors, 0.0, 10.0)

    X_scaled = X_vst * gene_scale_factors   # broadcasting

    # -----------------------------------------------------------------
    # 4️⃣ Build the affinity graph (MAGIC)
    # -----------------------------------------------------------------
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

    # Choose data representation according to the solver
    if solver == "approximate":
        data = graph.data_nu                     # Nyström approximation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)  # exact

    # -----------------------------------------------------------------
    # 5️⃣ Diffusion (t steps)
    # -----------------------------------------------------------------
    diff_op = graph.diff_op                      # cell‑cell transition matrix (sparse)
    imputed = scprep.utils.toarray(data)         # dense copy for multiplication

    for _ in range(t):
        imputed = diff_op.dot(imputed)

    if solver == "approximate":
        # Map Nyström back to the original gene space
        imputed = graph.inverse_transform(imputed, columns=None)

    # -----------------------------------------------------------------
    # 6️⃣ Undo gene‑wise scaling
    # -----------------------------------------------------------------
    imputed_unscaled = imputed / gene_scale_factors   # broadcasting

    # -----------------------------------------------------------------
    # 7️⃣ Inverse VST
    # -----------------------------------------------------------------
    if reverse_norm:
        # inverse of log1p is exp‑1
        X_imputed = np.expm1(imputed_unscaled)
    else:
        if transform == "anscombe":
            X_imputed = _anscombe_inverse(imputed_unscaled)
        elif transform == "sqrt":
            X_imputed = _sqrt_inverse(imputed_unscaled, offset)
        elif transform == "log1p":
            X_imputed = np.expm1(imputed_unscaled)
        else:
            raise ValueError(f"Unsupported transform='{transform}'")

    # -----------------------------------------------------------------
    # 8️⃣ Optional low‑rank SVD smoothing (helps MSE)
    # -----------------------------------------------------------------
    if low_rank and low_rank_components > 0:
        max_rank = min(n_cells, n_genes) - 1
        n_comp = int(min(low_rank_components, max_rank))
        X_imputed = _low_rank_smoothing(
            X_imputed, n_components=n_comp, random_state=random_state
        )

    # -----------------------------------------------------------------
    # 9️⃣ Rescale each cell back to its original library size
    # -----------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1) + eps
    scale_factors = raw_libsize / cell_sums
    X_imputed = X_imputed * scale_factors[:, None]   # broadcast

    # -----------------------------------------------------------------
    # 🔟 Gentle column‑wise shrinkage (move column sums toward raw)
    # -----------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # -----------------------------------------------------------------
    # 1️⃣1️⃣ Blend a tiny fraction of the raw counts (guards against over‑smoothing)
    # -----------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # -----------------------------------------------------------------
    # 1️⃣2️⃣ Hard threshold – push sub‑single‑molecule entries to zero
    # -----------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # -----------------------------------------------------------------
    # 1️⃣3️⃣ Final safety clip
    # -----------------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
