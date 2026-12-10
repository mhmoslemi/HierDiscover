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
def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """
    Variance‑stabilising square‑root transform (Anscombe/Freeman‑Tukey).

    Parameters
    ----------
    counts : (n_cells, n_genes) array‑like
        Raw integer counts (non‑negative).
    offset : float
        Small constant added before the square‑root (default 0.375).

    Returns
    -------
    np.ndarray
        √(counts + offset)
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """
    Inverse of the VST (x = y² – offset), clipped at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Output of ``_vst_transform``.
    offset : float
        Same offset used in the forward transform.

    Returns
    -------
    np.ndarray
        Approximate count‑scale values.
    """
    return np.clip(np.square(transformed) - offset, 0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Mild gene‑wise scaling that pushes column sums of ``imputed`` towards
    those of ``original``.

    Parameters
    ----------
    original, imputed : np.ndarray, shape (cells, genes)
        Original raw counts and the denoised matrix.
    shrink : float ∈ [0, 1]
        0 → no scaling, 1 → full correction of column sums.
    max_factor : float
        Upper bound for any scaling factor (prevents blow‑ups).

    Returns
    -------
    np.ndarray
        Scaled version of ``imputed``.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # protect against division by zero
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
    """
    Project ``X`` to a low‑rank subspace (TruncatedSVD) and reconstruct.
    This removes high‑frequency noise while keeping the matrix non‑negative.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Matrix to be smoothed (non‑negative entries).
    n_components : int
        Number of singular vectors kept.
    random_state : int or RandomState, optional
        Reproducibility for the randomized SVD algorithm.

    Returns
    -------
    np.ndarray
        Re‑constructed matrix (still non‑negative).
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
    return np.clip(X_rec, 0, None)


def _select_hvgs(variances: np.ndarray, max_hvgs: int = 2000) -> np.ndarray:
    """
    Return the column indices of the most variable genes.

    Parameters
    ----------
    variances : np.ndarray, shape (n_genes,)
        Per‑gene variance (or any dispersion measure).
    max_hvgs : int
        Upper bound on number of highly‑variable genes to keep.

    Returns
    -------
    np.ndarray
        Sorted (ascending) array of selected gene indices.
    """
    n_genes = variances.shape[0]
    max_hvgs = min(max_hvgs, n_genes)
    # pick the top‑variance genes
    idx = np.argsort(variances)[-max_hvgs:]
    # return them in original order (optional – not required)
    return np.sort(idx)


# -------------------------------------------------------------
#  Main denoising routine
# -------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "exact",            # prefer exact diffusion for PBMC
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 0.375,            # Anscombe/Freeman‑Tukey offset
    blend: float = 0.02,              # tiny raw‑count blend
    min_nonzero: float = 0.1,         # threshold to zero‑out sub‑molecule values
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 3.0,
    low_rank: bool = True,
    low_rank_components: int = 30,
    max_hvgs: int = 2000,             # number of genes used for graph construction
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a refined, variance‑stabilising
    MAGIC pipeline with HVG‑driven graph construction.

    The function returns a dense ``np.ndarray`` of the same shape as ``X``
    (still in count‑space).  All heavy computations respect the 2‑CPU budget
    and the ~400 s time limit.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI (or read) counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : see
        ``graphtools.Graph`` documentation.

    offset : float, default 0.375
        Offset for the variance‑stabilising √ transform (Freeman‑Tukey).

    blend : float ∈ [0, 1], default 0.02
        Fraction of the original raw counts mixed back into the final result.

    min_nonzero : float, default 0.1
        Values below this threshold are set to zero after library‑size back‑scaling
        (helps the Poisson loss).

    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gentle gene‑wise shrinkage to keep column sums close to the raw data.

    low_rank, low_rank_components :
        Light Truncated‑SVD smoothing applied after diffusion.

    max_hvgs : int, default 2000
        Upper bound on the number of highly‑variable genes used to build the
        cell–cell affinity graph.

    verbose : bool, default False
        Print a short diagnostic line when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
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

    # Preserve raw counts for later blending / gene‑wise shrinkage
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                     # per‑cell library sizes

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (VST) + per‑cell normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)               # √(counts + offset)

    # Normalise each cell to have unit sum (library‑size normalisation)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                    # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Identify highly‑variable genes (HVGs) for graph construction
    # ------------------------------------------------------------------
    gene_var = np.var(X_norm, axis=0, ddof=1)
    hvgs_idx = _select_hvgs(gene_var, max_hvgs=max_hvgs)

    # ------------------------------------------------------------------
    # 4️⃣  Gene‑wise variance scaling (applied **only** to HVGs)
    # ------------------------------------------------------------------
    eps = 1e-12
    gene_factor = np.ones(n_genes, dtype=np.float64)   # default = 1 (no scaling)

    # 1/σ scaling for the HVG set
    hvgs_std = np.sqrt(gene_var[hvgs_idx]) + eps
    factor_hvgs = 1.0 / hvgs_std
    factor_hvgs = np.clip(factor_hvgs, 0, max_gene_scale_factor)
    gene_factor[hvgs_idx] = factor_hvgs

    X_scaled = X_norm * gene_factor                       # broadcasting

    # ------------------------------------------------------------------
    # 5️⃣  Build the affinity graph **only** on HVGs
    # ------------------------------------------------------------------
    X_for_graph = X_scaled[:, hvgs_idx]

    graph = graphtools.Graph(
        X_for_graph,
        n_pca=n_pca if X_for_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 6️⃣  Diffusion on the *full* (scaled) matrix using the cell‑cell operator
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                     # sparse (cells × cells)
    imputed = X_scaled.copy()

    for _ in range(t):
        # diff_op is sparse; dot with dense matrix is efficient
        imputed = diff_op.dot(imputed)

    # ------------------------------------------------------------------
    # 7️⃣  Undo the HVG‑only scaling
    # ------------------------------------------------------------------
    imputed_unscaled = imputed / gene_factor          # broadcast division

    # ------------------------------------------------------------------
    # 8️⃣  Inverse VST (back to count‑like space)
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(imputed_unscaled, offset)

    # ------------------------------------------------------------------
    # 9️⃣  Optional low‑rank smoothing (helps MSE)
    # ------------------------------------------------------------------
    if low_rank and low_rank_components > 0:
        max_rank = min(n_cells, n_genes) - 1
        n_comp = int(min(low_rank_components, max_rank))
        X_imputed = _low_rank_smoothing(
            X_imputed, n_components=n_comp, random_state=random_state
        )

    # ------------------------------------------------------------------
    # 🔟  Re‑scale each cell to its original raw library size
    # ------------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed.sum(axis=1) + eps
    scale_factors = raw_libsize / cell_sums               # (cells,)
    X_imputed = X_imputed * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Gentle gene‑wise shrinkage (prevents blow‑up of column sums)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Blend a tiny fraction of the raw matrix (guards against over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Hard threshold – forces sub‑single‑molecule entries to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None and min_nonzero > 0:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical safety – eliminate possible tiny negatives
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
