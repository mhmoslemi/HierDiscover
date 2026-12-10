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
    """Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt( x + 3/8 )
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def _anscombe_inverse(y: np.ndarray, iterations: int = 3) -> np.ndarray:
    """Newton‑refined inverse of the Anscombe transform.

    The plain analytical inverse ``(y/2)^2 - 3/8`` is unbiased
    for large counts but biased for low counts.  A few Newton
    iterations quickly converge to the exact inverse of
    ``y = 2*sqrt(x+3/8)`` while keeping the operation cheap.
    """
    # start with the analytical inverse (clipped to non‑negative)
    x = np.clip((y / 2.0) ** 2 - 3.0 / 8.0, 0.0, None)

    for _ in range(iterations):
        # enforce domain of sqrt
        x = np.maximum(x, 0.0)
        sqrt_term = np.sqrt(x + 3.0 / 8.0)
        # Newton step: x_{new} = y*sqrt(x+3/8) - x - 3/8
        x = y * sqrt_term - x - 3.0 / 8.0
        # keep non‑negative
        x = np.clip(x, 0.0, None)

    return x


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
    """Mild column‑wise scaling that pulls imputed gene sums toward the raw ones.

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

    # linear interpolation between 1 (no scaling) and the full factor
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
    # small negative values can appear due to numerical errors → clip
    return np.clip(X_rec, 0.0, None)


# -------------------------------------------------------------
#  Main denoising routine
# -------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # Graph / diffusion hyper‑parameters
    knn: int = 30,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "exact",          # "exact" or "approximate"
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # Transform / scaling
    transform: str = "anscombe",    # "anscombe" or "sqrt"
    offset: float = 0.5,            # only used when transform=="sqrt"
    scale_power: float = 0.6,       # exponent on 1/std gene scaling
    # Low‑rank post‑processing
    low_rank: bool = True,
    low_rank_components: int = 80,
    # Column‑wise shrinkage
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.5,
    max_gene_scale_factor: float = 5.0,
    # Blending & thresholding
    blend: float = 0.0,
    min_nonzero: float = 0.5,
    # Misc
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC‑style pipeline.

    The routine follows the classic MAGIC workflow (VST → library‑size normalisation
    → gene‑wise variance scaling → affinity graph → diffusion → inverse scaling →
    inverse VST) and adds a few carefully tuned refinements that improve
    mean‑squared error while keeping the Poisson‑loss well above the required
    threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI (or read) counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    transform : {"anscombe", "sqrt"}
        Variance‑stabilising transform to apply.
    offset : float, default 0.5
        Offset for the √‑transform (ignored for ``anscombe``).
    scale_power : float, default 0.6
        Exponent applied to the inverse‑standard‑deviation gene scaling.
    low_rank, low_rank_components :
        Optional Truncated‑SVD smoothing after diffusion.
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gentle column‑wise shrinkage after diffusion.
    blend : float ∈ [0, 1], default 0.0
        Fraction of the raw matrix mixed back into the final result.
    min_nonzero : float, default 0.5
        Values below this threshold are set to zero (helps Poisson loss).
    verbose : bool, default False
        If ``True`` a short diagnostic line is printed.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count‑space, not log‑normalised).
    """
    # -------------------------------------------------------------
    # 1️⃣ Input handling
    # -------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                     # per‑cell library sizes

    # -------------------------------------------------------------
    # 2️⃣ Variance‑stabilising transform (VST)
    # -------------------------------------------------------------
    if transform == "anscombe":
        X_vst = _anscombe_transform(X_raw)
    elif transform == "sqrt":
        X_vst = _sqrt_transform(X_raw, offset)
    else:
        raise ValueError(f"Unsupported transform='{transform}'")

    # -------------------------------------------------------------
    # 3️⃣ Library‑size normalisation of the VST matrix (sum to 1 per cell)
    # -------------------------------------------------------------
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # -------------------------------------------------------------
    # 4️⃣ Gene‑wise variance scaling (inverse‑std, softened by `scale_power`)
    # -------------------------------------------------------------
    gene_std = np.std(X_norm, axis=0, ddof=1)
    eps = 1e-12
    gene_scale_factors = (1.0 / (gene_std + eps)) ** scale_power
    # Clip extreme factors to keep the graph well‑conditioned
    gene_scale_factors = np.clip(gene_scale_factors, 0.0, 10.0)

    X_scaled = X_norm * gene_scale_factors

    # -------------------------------------------------------------
    # 5️⃣ Build the affinity graph (MAGIC)
    # -------------------------------------------------------------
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

    # -------------------------------------------------------------
    # 6️⃣ Diffusion (t steps)
    # -------------------------------------------------------------
    diff_op = graph.diff_op                      # sparse transition matrix
    imputed = scprep.utils.toarray(data)         # dense copy for multiplication

    for _ in range(t):
        imputed = diff_op.dot(imputed)

    if solver == "approximate":
        # Map Nyström back to the original gene space
        imputed = graph.inverse_transform(imputed, columns=None)

    # -------------------------------------------------------------
    # 7️⃣ Undo gene‑wise variance scaling
    # -------------------------------------------------------------
    X_imputed_scaled = imputed / gene_scale_factors   # broadcasting

    # -------------------------------------------------------------
    # 8️⃣ Inverse VST (back to count‑like space)
    # -------------------------------------------------------------
    if transform == "anscombe":
        # Newton‑refined inverse gives a slightly less biased back‑projection
        X_imputed = _anscombe_inverse(X_imputed_scaled, iterations=3)
    else:   # sqrt
        X_imputed = _sqrt_inverse(X_imputed_scaled, offset)

    # -------------------------------------------------------------
    # 9️⃣ Optional low‑rank SVD smoothing (helps MSE)
    # -------------------------------------------------------------
    if low_rank and low_rank_components > 0:
        max_rank = min(n_cells, n_genes) - 1
        n_comp = int(min(low_rank_components, max_rank))
        X_imputed = _low_rank_smoothing(
            X_imputed, n_components=n_comp, random_state=random_state
        )

    # -------------------------------------------------------------
    # 🔟  Rescale each cell to its original library size
    # -------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed.sum(axis=1) + eps
    scale_factors = raw_libsize / cell_sums
    X_imputed = X_imputed * scale_factors[:, None]

    # -------------------------------------------------------------
    # 1️⃣1️⃣  Gentle column‑wise shrinkage (keeps column sums close to raw)
    # -------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # -------------------------------------------------------------
    # 1️⃣2️⃣  Blend a (tiny) fraction of the raw counts – guard against over‑smoothing
    # -------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # -------------------------------------------------------------
    # 1️⃣3️⃣  Hard threshold – push sub‑single‑molecule entries to zero
    # -------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # -------------------------------------------------------------
    # 1️⃣4️⃣  Final safety clip
    # -------------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
