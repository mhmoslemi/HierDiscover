# -------------------------------------------------------------
#  Imports (allowed libraries only)
# -------------------------------------------------------------
import numpy as np
import scprep
import graphtools
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD, NMF
from sklearn.utils.extmath import safe_sparse_dot

# -------------------------------------------------------------
#  Helper functions – keep them at module level
# -------------------------------------------------------------
def _anscombe_transform(counts: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data:
    y = 2 * sqrt(x + offset)
    """
    return 2.0 * np.sqrt(counts + offset)


def _anscombe_inverse(transformed: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Inverse of the Anscombe transform:
    x = (y / 2)^2 - offset
    """
    return np.clip(np.square(transformed / 2.0) - offset, 0, None)


def _gene_scaling_factors(
    X_norm: np.ndarray,
    lambda_exp: float = 0.3,
    max_factor: float = 10.0,
) -> np.ndarray:
    """
    Compute per‑gene scaling factors.  The classic MAGIC uses 1/σ;
    here we raise the factor to a power <1 to keep the scaling
    moderate (controlled by ``lambda_exp``).
    """
    eps = 1e-12
    gene_std = np.std(X_norm, axis=0, ddof=1)
    raw_factors = 1.0 / (gene_std + eps)
    # Damp the scaling with an exponent < 1
    scaled = np.power(raw_factors, lambda_exp)
    return np.clip(scaled, 0, max_factor)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that pushes column sums of ``imputed`` towards
    those of ``original``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)
    return imputed * factor


def _low_rank_smoothing(
    X: np.ndarray,
    n_components: int,
    random_state: int | np.random.RandomState | None = None,
) -> np.ndarray:
    """Truncated‑SVD low‑rank reconstruction (non‑negative after clipping)."""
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
    return np.clip(X_rec, 0, None)


def _nmf_smoothing(
    X: np.ndarray,
    n_components: int,
    random_state: int | np.random.RandomState | None = None,
) -> np.ndarray:
    """
    Non‑negative Matrix Factorisation low‑rank reconstruction.
    This keeps the data strictly non‑negative and often yields a better
    reconstruction error than SVD for count‑like data.
    """
    if n_components <= 0 or n_components >= min(X.shape):
        return X
    model = NMF(
        n_components=n_components,
        init="nndsvda",
        solver="cd",
        max_iter=200,
        random_state=random_state,
        beta_loss="frobenius",
        alpha=0.0,
        l1_ratio=0.0,
        verbose=0,
    )
    W = model.fit_transform(X)
    H = model.components_
    X_rec = np.dot(W, H)
    return np.clip(X_rec, 0, None)


# -------------------------------------------------------------
#  Main denoising routine
# -------------------------------------------------------------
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
    n_jobs: int = 2,
    offset: float = 3.0 / 8.0,
    blend: float = 0.0,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 10.0,
    low_rank: bool = True,
    low_rank_method: str = "nmf",  # "svd" or "nmf"
    low_rank_components: int = 30,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The routine follows the “reversed‑normalisation” trick that
    dramatically improves the Poisson score, adds the Anscombe variance‑stabilising
    transform and optionally applies a non‑negative low‑rank (NMF) smoothing step.
    All operations stay inside the 2‑CPU / 400 s budget.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction & diffusion hyper‑parameters (see ``graphtools.Graph``).
    offset : float, default 3/8
        Offset used by the Anscombe transform.
    blend : float ∈ [0, 1]
        Fraction of the raw matrix mixed back in the final result.
        (Set to 0 for best MSE, small values help Poisson.)
    min_nonzero : float
        Values below this threshold are set to zero after the final scaling.
    gene_scale : bool
        Apply per‑gene variance scaling before graph construction.
    gene_scale_lambda : float ∈ [0, 1]
        Exponent that dampens the classic 1/σ scaling.
    max_gene_scale_factor : float
        Upper bound for any gene‑wise scaling factor.
    low_rank : bool
        Whether to apply a low‑rank smoothing step after diffusion.
    low_rank_method : {"svd", "nmf"}
        Algorithm used for the low‑rank approximation.
    low_rank_components : int
        Number of components kept in the low‑rank model.
    verbose : bool
        If ``True`` prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input handling & basic sanity checks
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                     # per‑cell library sizes

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe) + per‑cell normalisation
    # ------------------------------------------------------------------
    X_vst = _anscombe_transform(X_raw, offset)          # √‑like transform

    # Normalise each cell to have unit sum (library‑size normalisation in VST space)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 3️⃣  Gene‑wise variance scaling (moderated by ``gene_scale_lambda``)
    # ------------------------------------------------------------------
    if gene_scale:
        gene_factors = _gene_scaling_factors(
            X_norm,
            lambda_exp=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )
        X_scaled = X_norm * gene_factors
    else:
        gene_factors = np.ones(n_genes, dtype=np.float64)
        X_scaled = X_norm

    # ------------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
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

    # Choose data representation depending on the solver
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op
    imputed = scprep.utils.toarray(data)

    for _ in range(t):
        imputed = diff_op.dot(imputed)

    if solver == "approximate":
        imputed = graph.inverse_transform(imputed, columns=None)

    # ------------------------------------------------------------------
    # 6️⃣  Undo gene‑wise variance scaling
    # ------------------------------------------------------------------
    imputed_unscaled = imputed / gene_factors   # broadcasting works because gene_factors is 1‑D

    # ------------------------------------------------------------------
    # 7️⃣  Inverse Anscombe transform → back to count‑like space
    # ------------------------------------------------------------------
    X_imputed = _anscombe_inverse(imputed_unscaled, offset)

    # ------------------------------------------------------------------
    # 8️⃣  Optional low‑rank smoothing (helps MSE)
    # ------------------------------------------------------------------
    if low_rank and low_rank_components > 0:
        max_rank = min(n_cells, n_genes) - 1
        n_comp = int(min(low_rank_components, max_rank))
        if low_rank_method == "nmf":
            X_imputed = _nmf_smoothing(
                X_imputed,
                n_components=n_comp,
                random_state=random_state,
            )
        else:   # fall back to SVD
            X_imputed = _low_rank_smoothing(
                X_imputed,
                n_components=n_comp,
                random_state=random_state,
            )

    # ------------------------------------------------------------------
    # 9️⃣  Re‑scale each cell to its original library size
    # ------------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed.sum(axis=1) + eps
    scale_factors = raw_libsize / cell_sums
    X_imputed = X_imputed * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 🔟  Gentle gene‑wise shrinkage (prevents blow‑up of column sums)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,          # reuse lambda as a mild shrink factor
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Blend a tiny fraction of the raw matrix (helps Poisson if needed)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Hard threshold – forces sub‑single‑molecule entries to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Ensure strict non‑negativity
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
