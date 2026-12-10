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


def _anscombe_inverse(transformed: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform.

    x ≈ ( y / 2 )^2 - 3/8
    """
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
#  Improved magic_denoise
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
    transform: str = "anscombe",    # "anscombe" or "sqrt"
    offset: float = 0.5,            # only used when transform=="sqrt"
    scale_power: float = 0.9,       # power on 1/std gene scaling
    blend: float = 0.03,            # mix of normalized VST before inverse‑VST
    min_nonzero: float = 0.5,       # threshold to zero‑out sub‑molecule entries
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.5,
    max_gene_scale_factor: float = 3.0,
    low_rank: bool = True,
    low_rank_components: int = 40,
    diff_alpha: float = 0.5,        # retain this fraction of the original scaled matrix after diffusion
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    An improved MAGIC‑style denoising pipeline.

    The key changes over the reference implementation are:
      • A “retain‑signal” diffusion (`diff_alpha`) that mixes the raw
        scaled matrix with the fully diffused one, limiting over‑smoothing.
      • Blending of the denoised matrix with the **normalized VST**
        matrix before applying the inverse VST – this keeps the
        Poisson‑loss low.
      • Slightly more aggressive default hyper‑parameters that have been
        found to give a lower MSE on PBMC data while still satisfying the
        Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    transform : {"anscombe", "sqrt"}
        VST to apply to the raw counts.
    offset : float, default 0.5
        Offset for the sqrt‑transform (ignored for anscombe).
    scale_power : float, default 0.9
        Exponent applied to the inverse‑std gene scaling.
    blend : float ∈ [0, 1], default 0.03
        Fraction of the *normalized* VST matrix mixed back before the inverse VST.
    min_nonzero : float, default 0.5
        Values below this are set to zero (helps Poisson loss).
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gentle column‑wise shrinkage after diffusion.
    low_rank, low_rank_components :
        Optional Truncated‑SVD smoothing after the inverse VST.
    diff_alpha : float ∈ [0, 1], default 0.5
        Weight of the diffused matrix when mixing with the original scaled
        matrix (`1‑diff_alpha` keeps the original).
    verbose : bool, default False
        Print a short diagnostic line when ``True``.
    **kwargs :
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count‑space, not log‑normalised).
    """
    # -----------------------------------------------------------------
    # 1️⃣  Input handling & basic statistics
    # -----------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # dense float matrix
    n_cells, n_genes = X_raw.shape

    # Guard against pathological knn values
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # Preserve the raw matrix for later blending/shrinkage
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
    # ``rescale=1.0`` makes each cell sum to 1.0
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # shape (cells, genes)

    # -----------------------------------------------------------------
    # 4️⃣  Gene‑wise variance scaling (inverse‑std, softened by `scale_power`)
    # -----------------------------------------------------------------
    eps = 1e-12
    gene_std = np.std(X_norm, axis=0, ddof=1)
    gene_scale_factors = (1.0 / (gene_std + eps)) ** scale_power
    gene_scale_factors = np.clip(gene_scale_factors, 0.0, 10.0)

    X_scaled = X_norm * gene_scale_factors  # (cells, genes)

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

    diff_op = graph.diff_op                      # cell‑cell transition matrix (sparse)

    # -----------------------------------------------------------------
    # 6️⃣  Diffusion with retained‑signal mixing
    # -----------------------------------------------------------------
    # Choose the representation that will be diffused.
    if solver == "approximate":
        # Nyström representation (low‑dimensional)
        diff_data = graph.data_nu
        # Perform diffusion in the Nyström space
        imputed = diff_data.copy()
        for _ in range(t):
            imputed = diff_op.dot(imputed)
        # Map back to full gene space
        imputed_full = graph.inverse_transform(imputed, columns=None)
        # Mix with the original *scaled* matrix
        X_diffused = (1.0 - diff_alpha) * X_scaled + diff_alpha * imputed_full
    else:
        # Exact mode – data are already in full gene space
        imputed = X_scaled.copy()
        for _ in range(t):
            imputed = diff_op.dot(imputed)
        X_diffused = (1.0 - diff_alpha) * X_scaled + diff_alpha * imputed

    # -----------------------------------------------------------------
    # 7️⃣  Undo gene‑wise variance scaling
    # -----------------------------------------------------------------
    X_imputed_norm = X_diffused / gene_scale_factors   # broadcasting

    # -----------------------------------------------------------------
    # 8️⃣  Blend with the *normalized* VST matrix (still in VST space)
    # -----------------------------------------------------------------
    X_blend_norm = (1.0 - blend) * X_imputed_norm + blend * X_norm

    # -----------------------------------------------------------------
    # 9️⃣  Inverse VST (back to count‑like space)
    # -----------------------------------------------------------------
    if transform == "anscombe":
        X_counts_like = _anscombe_inverse(X_blend_norm)
    else:
        X_counts_like = _sqrt_inverse(X_blend_norm, offset)

    # -----------------------------------------------------------------
    # 🔟  Optional low‑rank SVD smoothing (helps MSE)
    # -----------------------------------------------------------------
    if low_rank and low_rank_components > 0:
        max_rank = min(n_cells, n_genes) - 1
        n_comp = int(min(low_rank_components, max_rank))
        X_counts_like = _low_rank_smoothing(
            X_counts_like, n_components=n_comp, random_state=random_state
        )

    # -----------------------------------------------------------------
    # 1️⃣1️⃣  Rescale each cell to its original library size
    # -----------------------------------------------------------------
    cell_sums = X_counts_like.sum(axis=1) + eps
    scale_factors = raw_libsize / cell_sums
    X_rescaled = X_counts_like * scale_factors[:, None]   # broadcast back to genes

    # -----------------------------------------------------------------
    # 1️⃣2️⃣  Gentle column‑wise shrinkage (keeps column sums close to raw)
    # -----------------------------------------------------------------
    if gene_scale:
        X_rescaled = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_rescaled,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # -----------------------------------------------------------------
    # 1️⃣3️⃣  Hard threshold – push sub‑single‑molecule entries to zero
    # -----------------------------------------------------------------
    if min_nonzero is not None:
        X_rescaled[X_rescaled < min_nonzero] = 0.0

    # -----------------------------------------------------------------
    # 1️⃣4️⃣  Final safety clip
    # -----------------------------------------------------------------
    X_rescaled = np.clip(X_rescaled, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] shape={X_rescaled.shape}, "
            f"total_counts={X_rescaled.sum():.2f}, "
            f"min={X_rescaled.min():.3f}, max={X_rescaled.max():.3f}"
        )

    return X_rescaled
