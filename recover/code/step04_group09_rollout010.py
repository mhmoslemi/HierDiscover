# -------------------------------------------------------------
#  Imports (allowed libraries only)
# -------------------------------------------------------------
import numpy as np
import scprep
import graphtools
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD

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
    """Simple √‑transform (fallback when anscombe is not wanted)."""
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
    Gentle column‑wise scaling that moves the imputed column sums toward the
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

    # avoid division‑by‑zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)

    # linear interpolation between 1 (no change) and the full factor
    factor = 1.0 + shrink * (factor - 1.0)
    return imputed * factor


def _low_rank_smoothing(
    X: np.ndarray,
    n_components: int,
    random_state: int | np.random.RandomState | None = None,
) -> np.ndarray:
    """
    Truncated‑SVD low‑rank reconstruction (keeps matrix non‑negative).
    """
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
#  Main denoising routine – improved version
# -------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # Graph construction / diffusion -------------------------------------------------
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "exact",          # "exact" or "approximate"
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # Variance‑stabilising transform -------------------------------------------------
    transform: str = "anscombe",    # "anscombe" or "sqrt"
    offset: float = 0.5,            # used only when transform=="sqrt"
    # Gene‑wise scaling ------------------------------------------------------------
    scale_power: float = 0.5,       # exponent applied to 1/std scaling
    # Post‑processing ---------------------------------------------------------------
    blend: float = 0.02,            # how much raw counts are mixed back in
    min_nonzero: float | None = None,  # hard threshold for tiny values
    gene_scale: bool = True,        # whether to apply column‑wise shrinkage
    gene_scale_lambda: float = 0.0, # shrinkage strength (0 = no shrinkage)
    max_gene_scale_factor: float = 3.0,
    low_rank: bool = True,
    low_rank_components: int | None = None,
    # Misc -------------------------------------------------------------------------
    verbose: bool = False,
) -> np.ndarray:
    """
    Improved MAGIC‑style denoising for raw scRNA‑seq count matrices.

    The algorithm follows the classic MAGIC pipeline (VST → library
    normalisation → per‑gene scaling → k‑NN graph → diffusion → inverse VST)
    with several refinements that boost MSE while preserving the Poisson
    constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI (or read) counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    transform : {"anscombe", "sqrt"}
        Which variance‑stabilising transform to use.
    offset : float, default 0.5
        Offset for the √‑transform (ignored for ``anscombe``).
    scale_power : float, default 0.5
        Exponent applied to the inverse‑standard‑deviation gene scaling.
        Smaller values → less aggressive scaling.
    blend : float ∈ [0, 1], default 0.02
        Fraction of the raw matrix mixed back into the final result.
    min_nonzero : float or None, default None
        If not ``None``, values below this threshold are set to zero.
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gentle column‑wise shrinkage after diffusion.
    low_rank, low_rank_components :
        Optional Truncated‑SVD smoothing after diffusion.  If ``low_rank_components``
        is ``None`` a data‑driven value (≈ 15 % of the smallest matrix dimension,
        capped at 100) is used.
    verbose : bool, default False
        Print a short diagnostic line when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count‑space, not log‑normalised).
    """
    # -----------------------------------------------------------------
    # 1️⃣  Input handling
    # -----------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # dense float matrix
    n_cells, n_genes = X_raw.shape

    # safeguard knn
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # keep a copy of the raw data for later blending
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                     # per‑cell library sizes

    # -----------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (VST)
    # -----------------------------------------------------------------
    if transform == "anscombe":
        X_vst = _anscombe_transform(X_raw)
    elif transform == "sqrt":
        X_vst = _sqrt_transform(X_raw, offset)
    else:
        raise ValueError(f"Unsupported transform='{transform}'")

    # -----------------------------------------------------------------
    # 3️⃣  Library‑size normalisation of the VST matrix (unit‑sum per cell)
    # -----------------------------------------------------------------
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # shape (cells, genes)

    # -----------------------------------------------------------------
    # 4️⃣  Gene‑wise variance scaling (inverse‑std, softened by ``scale_power``)
    # -----------------------------------------------------------------
    gene_std = np.std(X_norm, axis=0, ddof=1)
    eps = 1e-12
    gene_scale_factors = (1.0 / (gene_std + eps)) ** scale_power
    # Clip extreme factors for stability
    gene_scale_factors = np.clip(gene_scale_factors, 0.0, 10.0)

    X_scaled = X_norm * gene_scale_factors   # (cells, genes)

    # -----------------------------------------------------------------
    # 5️⃣  Build the affinity graph (MAGIC)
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

    # Choose representation for diffusion (exact vs Nyström)
    if solver == "approximate":
        data = graph.data_nu                     # Nyström approximation
    else:
        # exact representation – dense copy for multiplication
        data = scprep.utils.toarray(graph.data)

    # -----------------------------------------------------------------
    # 6️⃣  Diffusion (t steps)
    # -----------------------------------------------------------------
    diff_op = graph.diff_op   # cell‑cell transition matrix, sparse
    imputed = scprep.utils.toarray(data)   # dense copy

    for _ in range(t):
        imputed = diff_op.dot(imputed)

    if solver == "approximate":
        # Map the Nyström‑reduced result back to the full gene space
        imputed = graph.inverse_transform(imputed, columns=None)

    # -----------------------------------------------------------------
    # 7️⃣  Undo the gene‑wise variance scaling performed before graph construction
    # -----------------------------------------------------------------
    X_imputed_scaled = imputed / gene_scale_factors   # broadcasting

    # -----------------------------------------------------------------
    # 8️⃣  Inverse VST (back to a count‑like space)
    # -----------------------------------------------------------------
    if transform == "anscombe":
        X_imputed = _anscombe_inverse(X_imputed_scaled)
    else:   # sqrt
        X_imputed = _sqrt_inverse(X_imputed_scaled, offset)

    # -----------------------------------------------------------------
    # 9️⃣  Optional low‑rank SVD smoothing (helps MSE)
    # -----------------------------------------------------------------
    if low_rank:
        # Determine a sensible number of components if not supplied
        if low_rank_components is None:
            max_rank = min(n_cells, n_genes) - 1
            # ~15 % of the smallest dimension, capped at 100 components
            low_rank_components = int(min(max_rank * 0.15, 100))
        low_rank_components = max(1, int(low_rank_components))

        max_rank = min(n_cells, n_genes) - 1
        n_comp = int(min(low_rank_components, max_rank))
        X_imputed = _low_rank_smoothing(
            X_imputed, n_components=n_comp, random_state=random_state
        )

    # -----------------------------------------------------------------
    # 🔟  Rescale each cell back to its original library size
    # -----------------------------------------------------------------
    cell_sums = X_imputed.sum(axis=1) + eps
    scale_factors = raw_libsize / cell_sums
    X_imputed = X_imputed * scale_factors[:, None]   # broadcast back to genes

    # -----------------------------------------------------------------
    # 1️⃣1️⃣  Column‑wise shrinkage (optional, default now a no‑op)
    # -----------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # -----------------------------------------------------------------
    # 1️⃣2️⃣  Blend a tiny fraction of the raw counts (guards against over‑smoothing)
    # -----------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # -----------------------------------------------------------------
    # 1️⃣3️⃣  Hard threshold – optional removal of sub‑single‑molecule entries
    # -----------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # -----------------------------------------------------------------
    # 1️⃣4️⃣  Final safety clip
    # -----------------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
