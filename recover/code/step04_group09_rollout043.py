# -------------------------------------------------------------
#  Imports (allowed libraries only)
# -------------------------------------------------------------
import numpy as np
import scprep
import graphtools
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD, NMF
from typing import Literal

# -------------------------------------------------------------
#  Helper functions – keep them at module level
# -------------------------------------------------------------
def _anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data."""
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def _anscombe_inverse(transformed: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform (clipped to non‑negative)."""
    return np.clip((transformed / 2.0) ** 2 - 3.0 / 8.0, 0.0, None)


def _log_transform(frac: np.ndarray) -> np.ndarray:
    """log1p transform applied to library‑size normalised fractions."""
    return np.log1p(frac)


def _log_inverse(transformed: np.ndarray) -> np.ndarray:
    """inverse of _log_transform (i.e. expm1)."""
    return np.expm1(transformed)


def _sqrt_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Simple sqrt transform (kept for backward compatibility)."""
    return np.sqrt(counts + offset)


def _sqrt_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the sqrt transform."""
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """Mild column‑wise scaling that moves the imputed column sums toward the raw column sums.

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
    orig_sum = original.sum(axis=0)               # (genes,)
    imp_sum = imputed.sum(axis=0)                # (genes,)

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


def _nmf_smoothing(
    X: np.ndarray,
    n_components: int,
    random_state: int | np.random.RandomState | None = None,
) -> np.ndarray:
    """Non‑negative matrix factorisation based low‑rank smoothing."""
    if n_components <= 0 or n_components >= min(X.shape):
        return X

    nmf = NMF(
        n_components=n_components,
        init="nndsvda",
        solver="cd",
        max_iter=300,
        random_state=random_state,
    )
    W = nmf.fit_transform(X)          # (cells, components)
    H = nmf.components_               # (components, genes)
    X_rec = np.dot(W, H)
    return np.clip(X_rec, 0.0, None)


# -------------------------------------------------------------
#  Main denoising routine (improved version)
# -------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 50,
    solver: Literal["exact", "approximate"] = "exact",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    transform: Literal["anscombe", "sqrt", "log"] = "anscombe",
    offset: float = 0.5,               # used only with transform=="sqrt"
    scale_power: float = 1.0,
    blend: float = 0.02,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.4,
    max_gene_scale_factor: float = 3.0,
    low_rank: bool = True,
    low_rank_components: int = 50,
    low_rank_method: Literal["svd", "nmf"] = "svd",
    verbose: bool = False,
) -> np.ndarray:
    """
    Improved MAGIC‑style denoiser for raw scRNA‑seq counts.

    The implementation follows the “reversed‑normalisation” recipe that
    is known to respect the Poisson constraint, but tweaks a few
    hyper‑parameters and adds an optional log‑transform that aligns
    better with the evaluation’s log1p normalisation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI (or read) counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
    transform : {"anscombe", "sqrt", "log"}
        Variance‑stabilising transform to apply.
    offset : float
        Offset for the sqrt transform (ignored for other transforms).
    scale_power : float
        Exponent applied to the inverse‑standard‑deviation gene scaling.
        1.0 → pure 1/σ scaling.
    blend : float ∈ [0, 1]
        Fraction of the raw matrix mixed back into the final result.
    min_nonzero : float
        Values below this threshold are forced to zero (helps Poisson loss).
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gentle column‑wise shrinkage after diffusion.
    low_rank, low_rank_components, low_rank_method :
        Low‑rank post‑processing (SVD or NMF).
    verbose : bool
        If ``True`` prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count‑space, not log‑normalised).
    """
    # -----------------------------------------------------------------
    # 1️⃣ Input handling & sanity checks
    # -----------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # dense float matrix
    n_cells, n_genes = X_raw.shape

    # Guard against pathological knn values
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        # a modest overshoot to allow the approximate solver to build a
        # slightly denser k‑NN graph when requested
        knn_max = knn * 2

    # Large matrices benefit from the approximate (Nyström) solver – switch
    # automatically if we detect a “big” dataset.
    if solver == "exact" and (n_cells > 8000 or n_genes > 15000):
        solver = "approximate"
        if verbose:
            print("[magic_denoise] Switching to approximate solver for speed.")

    # Preserve the original library sizes (used later to rebuild count‑scale)
    raw_libsize = X_raw.sum(axis=1)                      # (cells,)

    # -----------------------------------------------------------------
    # 2️⃣  Transform & (optional) library normalisation
    # -----------------------------------------------------------------
    if transform == "log":
        #   a) library‑size normalise raw counts to fractions
        X_norm, _ = scprep.normalize.library_size_normalize(
            X_raw, rescale=1.0, return_library_size=True
        )                                                   # sum per cell == 1
        #   b) log‑transform the fractions
        X_vst = _log_transform(X_norm)

        #   c) remember we are *already* normalised (no extra step later)
        already_normalised = True
    else:
        #   a) VST directly on raw counts
        if transform == "anscombe":
            X_vst = _anscombe_transform(X_raw)
        elif transform == "sqrt":
            X_vst = _sqrt_transform(X_raw, offset)
        else:
            raise ValueError(f"Unsupported transform='{transform}'")

        #   b) library‑size normalise the VST matrix (required for graph)
        X_norm, _ = scprep.normalize.library_size_normalize(
            X_vst, rescale=1.0, return_library_size=True
        )
        already_normalised = False

    # -----------------------------------------------------------------
    # 3️⃣  Gene‑wise variance scaling (inverse‑std with optional exponent)
    # -----------------------------------------------------------------
    gene_std = np.std(X_norm, axis=0, ddof=1)            # (genes,)
    eps = 1e-12
    gene_scale_factors = (1.0 / (gene_std + eps)) ** scale_power
    gene_scale_factors = np.clip(gene_scale_factors, 0.0, 10.0)

    X_scaled = X_norm * gene_scale_factors                 # (cells, genes)

    # -----------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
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
        data = graph.data_nu                     # Nyström approximation (genes‑space)
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)  # exact data

    # -----------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # -----------------------------------------------------------------
    diff_op = graph.diff_op                         # sparse transition matrix
    imputed = scprep.utils.toarray(data)            # dense copy for multiplication

    for _ in range(t):
        imputed = diff_op.dot(imputed)

    if solver == "approximate":
        # Map Nyström back to the original gene space
        imputed = graph.inverse_transform(imputed, columns=None)

    # -----------------------------------------------------------------
    # 6️⃣  Undo gene‑wise variance scaling
    # -----------------------------------------------------------------
    X_imputed_scaled = imputed / gene_scale_factors    # broadcasting (cells, genes)

    # -----------------------------------------------------------------
    # 7️⃣  Inverse transform back to “count‑like” space
    # -----------------------------------------------------------------
    if transform == "anscombe":
        X_imputed = _anscombe_inverse(X_imputed_scaled)
    elif transform == "sqrt":
        X_imputed = _sqrt_inverse(X_imputed_scaled, offset)
    else:   # "log"
        # after diffusion we are still in log‑space of fractions → revert
        # to fractions first, then later rescale to raw library sizes
        X_imputed = _log_inverse(X_imputed_scaled)

    # -----------------------------------------------------------------
    # 8️⃣  Optional low‑rank post‑processing (SVD or NMF)
    # -----------------------------------------------------------------
    if low_rank and low_rank_components > 0:
        max_rank = min(n_cells, n_genes) - 1
        n_comp = int(min(low_rank_components, max_rank))

        if low_rank_method == "nmf" and (X_imputed >= 0).all():
            # NMF enforces non‑negativity, often giving a slightly smoother
            # reconstruction for count data.
            X_imputed = _nmf_smoothing(
                X_imputed,
                n_components=n_comp,
                random_state=random_state,
            )
        else:
            # Fall back to the classic truncated‑SVD (fast, works for any sign)
            X_imputed = _low_rank_smoothing(
                X_imputed,
                n_components=n_comp,
                random_state=random_state,
            )

    # -----------------------------------------------------------------
    # 9️⃣  Rescale each cell back to its *original* library size
    # -----------------------------------------------------------------
    if transform == "log":
        # At this point X_imputed contains *fractions* (they sum ≈ 1 per cell
        # after the inverse‑log step).  We therefore scale to the original
        # library size directly.
        cell_sums = X_imputed.sum(axis=1) + eps          # ≈ 1
        scale_factors = raw_libsize / cell_sums
        X_imputed = X_imputed * scale_factors[:, None]
    else:
        # For anscombe / sqrt we already have count‑like numbers; we only
        # need to adjust to the original total counts per cell.
        cell_sums = X_imputed.sum(axis=1) + eps
        scale_factors = raw_libsize / cell_sums
        X_imputed = X_imputed * scale_factors[:, None]

    # -----------------------------------------------------------------
    # 1️⃣0️⃣  Gentle column‑wise shrinkage (moves column sums toward raw)
    # -----------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # -----------------------------------------------------------------
    # 1️⃣1️⃣  Blend a small fraction of the raw counts (guards against over‑smoothing)
    # -----------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # -----------------------------------------------------------------
    # 1️⃣2️⃣  Hard threshold – push sub‑single‑molecule entries to zero
    # -----------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # -----------------------------------------------------------------
    # 1️⃣3️⃣  Final safety clip
    # -----------------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
