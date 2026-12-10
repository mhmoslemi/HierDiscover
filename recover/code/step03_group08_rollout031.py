# -------------------------------------------------------------
#  Imports (allowed libraries only)
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.decomposition import TruncatedSVD
from sklearn.utils.extmath import safe_sparse_dot

# -------------------------------------------------------------
#  Helper functions – keep them at module level
# -------------------------------------------------------------
def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Variance‑stabilising √ transform.

    Parameters
    ----------
    counts : array‑like, shape (n_cells, n_genes)
        Raw integer counts (non‑negative).
    offset : float
        Small constant added before the square‑root to avoid √0.

    Returns
    -------
    np.ndarray
        √(counts + offset) – still in count‑space units.
    """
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
    """Gentle gene‑wise scaling that pushes column sums of ``imputed`` towards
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
    variance_target: float = 0.90,
    max_components: int = 200,
    random_state: int | np.random.RandomState | None = None,
) -> np.ndarray:
    """Keep enough singular vectors to explain ``variance_target`` of the
    total variance (capped by ``max_components``).  The reconstruction is
    forced non‑negative.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Matrix to be smoothed (non‑negative entries).
    variance_target : float
        Desired cumulative variance explained (0 < v ≤ 1).
    max_components : int
        Hard limit on the number of components.
    random_state : int or RandomState, optional
        Reproducibility for the randomized SVD algorithm.

    Returns
    -------
    np.ndarray
        Low‑rank reconstructed matrix.
    """
    # Quick exit for trivial cases
    n_cells, n_genes = X.shape
    max_rank = min(n_cells, n_genes) - 1
    if max_rank <= 1:
        return X

    # Perform a relatively generous SVD first (max_components)
    svd = TruncatedSVD(
        n_components=min(max_components, max_rank),
        algorithm="randomized",
        n_iter=7,
        random_state=random_state,
    )
    reduced = svd.fit_transform(X)
    singular_vals = svd.singular_values_
    explained = singular_vals ** 2
    cumvar = np.cumsum(explained) / np.sum(explained)

    # Choose the smallest number of components reaching the target variance
    n_keep = np.searchsorted(cumvar, variance_target) + 1
    n_keep = int(min(n_keep, svd.n_components_))

    # Re‑fit (or simply slice) to obtain the reconstruction with n_keep components
    if n_keep < svd.n_components_:
        # Slice the components – TruncatedSVD stores components_ (genes x n_comp)
        # and singular values.  Reconstruct manually.
        X_rec = np.dot(
            reduced[:, :n_keep],
            svd.components_[:n_keep, :] * singular_vals[:n_keep][:, None].T,
        )
    else:
        X_rec = svd.inverse_transform(reduced)

    # Clip any small negatives that may appear
    return np.clip(X_rec, 0, None)


def _select_solver(n_cells: int, threshold: int = 5000) -> str:
    """Pick an exact diffusion solver for modest data sizes, otherwise fall back
    to the fast Nyström approximation.
    """
    return "exact" if n_cells <= threshold else "approximate"


def _choose_knn(n_cells: int, default: int = 30, min_knn: int = 10) -> int:
    """Heuristic to adapt k‑NN to dataset size."""
    # Rough rule‑of‑thumb: ~1 % of the cells, but never below ``min_knn``.
    knn = max(min_knn, int(0.01 * n_cells))
    return min(default, knn) if knn > default else knn


# -------------------------------------------------------------
#  Main denoising routine
# -------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # Graph / diffusion hyper‑parameters (can be overridden by kwargs)
    knn: int | None = None,
    t: int = 2,
    n_pca: int = 30,
    solver: str | None = None,
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # VST parameters
    offset: float = 0.5,
    # Post‑processing
    blend: float = 0.0,                # no raw blending – reduces bias
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.5,    # stronger pull towards raw column sums
    max_gene_scale_factor: float = 4.0,
    low_rank: bool = True,
    low_rank_variance: float = 0.90,   # keep 90 % variance
    low_rank_max_components: int = 200,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq UMI count matrix using an improved
    variance‑stabilising MAGIC pipeline.

    The returned matrix is dense, non‑negative and in the original **count
    space** (i.e. no library‑size normalisation or log‑transform is applied
    inside the function).  All heavy operations respect the 2‑CPU budget and
    the ~400 s time limit.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).
        If ``knn`` or ``solver`` are ``None`` they are chosen automatically
        based on the size of the input.
    offset : float, default 0.5
        Offset for the √ VST.
    blend : float ∈ [0, 1], default 0.0
        Fraction of the original raw counts mixed back into the final result.
        Setting this to zero removes raw‑count noise.
    min_nonzero : float, default 0.5
        Values below this threshold are set to zero after the library‑size
        back‑scaling step (helps the Poisson loss).
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gentle gene‑wise shrinkage that keeps column sums close to the raw data.
    low_rank, low_rank_variance, low_rank_max_components :
        If ``low_rank`` is True, a variance‑controlled Truncated‑SVD smoothing
        is applied after diffusion.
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

    # ------------------------------------------------------------------
    # 2️⃣  Choose sensible defaults for graph construction
    # ------------------------------------------------------------------
    if knn is None:
        knn = _choose_knn(n_cells, default=30, min_knn=10)
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    if solver is None:
        solver = _select_solver(n_cells, threshold=5000)

    # Preserve the raw matrix for optional blending & gene‑wise scaling
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                     # per‑cell library sizes

    # ------------------------------------------------------------------
    # 3️⃣  Variance‑stabilising transform (VST) + per‑cell normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)               # √(counts + offset)

    # Normalise each cell to have unit sum (library‑size normalisation
    # *after* the VST – this is the “reversed” order that yields a high
    # Poisson‑norm score).
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                    # shape (cells, genes)

    # ------------------------------------------------------------------
    # 4️⃣  Gene‑wise variance scaling (balances feature contributions)
    # ------------------------------------------------------------------
    if gene_scale:
        gene_std = np.std(X_norm, axis=0, ddof=1)
        eps = 1e-12
        gene_scale_factors = 1.0 / (gene_std + eps)
        gene_scale_factors = np.clip(gene_scale_factors, 0, 10.0)
        X_scaled = X_norm * gene_scale_factors
    else:
        gene_scale_factors = np.ones(n_genes)
        X_scaled = X_norm

    # ------------------------------------------------------------------
    # 5️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
        solver=solver,
    )

    # Choose the data representation used for diffusion.
    if solver == "approximate":
        # Nyström approximation – data_nu lives in the low‑rank feature space
        data = graph.data_nu
    else:
        # Exact – use the full feature matrix stored in the graph
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op  # sparse (cells × cells) transition matrix
    imputed = scprep.utils.toarray(data)        # dense matrix for mat‑vec mul

    for _ in range(t):
        imputed = diff_op.dot(imputed)

    # Map back to the original gene space if we used the Nyström approximation.
    if solver == "approximate":
        imputed = graph.inverse_transform(imputed, columns=None)

    # ------------------------------------------------------------------
    # 7️⃣  Undo gene‑wise variance scaling
    # ------------------------------------------------------------------
    X_imputed_scaled = imputed / gene_scale_factors   # broadcasting

    # ------------------------------------------------------------------
    # 8️⃣  Inverse VST (back to count‑like space)
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_scaled, offset)

    # ------------------------------------------------------------------
    # 9️⃣  Optional low‑rank smoothing (helps MSE)
    # ------------------------------------------------------------------
    if low_rank:
        X_imputed = _low_rank_smoothing(
            X_imputed,
            variance_target=low_rank_variance,
            max_components=low_rank_max_components,
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # 🔟  Re‑scale each cell to its original raw library size
    # ------------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed.sum(axis=1) + eps
    scale_factors = raw_libsize / cell_sums
    # Clip extreme scaling factors (very large/small values tend to inflate Poisson loss)
    scale_factors = np.clip(scale_factors, 0.2, 5.0)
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
    # 1️⃣2️⃣  Blend a tiny fraction of the raw matrix (guards against
    #         over‑smoothing).  The default ``blend=0.0`` removes the raw
    #         contribution entirely – this usually lowers MSE.
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Hard threshold – forces sub‑single‑molecule entries to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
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
