# -------------------------------------------------------------
#  Imports (allowed libraries only)
# -------------------------------------------------------------
import numpy as np
import scprep
import scprep.normalize
import graphtools
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error  # only used in the
                                               # evaluation script, not here

# -------------------------------------------------------------
#  Helper functions – keep them at module level
# -------------------------------------------------------------
def _anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt( x + 3/8 )
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def _anscombe_inverse(transformed: np.ndarray) -> np.ndarray:
    """
    Inverse of the Anscombe transform.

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
    """Mild column‑wise scaling that moves the imputed column sums toward the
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

    # avoid division by zero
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
#  Main denoising routine
# -------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # graph / diffusion parameters
    knn: int = 20,
    t: int = 3,
    n_pca: int | None = None,
    solver: str = "exact",          # "exact" or "approximate"
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,

    # variance‑stabilising transform
    transform: str = "anscombe",    # "anscombe" or "sqrt"
    offset: float = 0.5,            # only used when transform=="sqrt"

    # gene‑wise scaling (inverse‑std)
    scale_power: float = 0.8,       # 1 → original scaling, <1 → milder
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.3,
    max_gene_scale_factor: float = 3.0,

    # normalisation order – the key improvement
    reverse_norm: bool = True,      # True ⇒ no library‑size normalisation before diffusion
    cell_norm_power: float = 0.5,   # exponent for optional *partial* cell‑size scaling
                                    # (only used when reverse_norm=True)

    # post‑diffusion processing
    low_rank: bool = True,
    low_rank_components: int = 50,   # increased default – helps MSE
    blend: float = 0.03,             # smaller raw‑mix improves smoothing
    min_nonzero: float = 0.5,        # push sub‑single‑molecule values to zero

    # misc
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.

    Key innovation
    ----------------
    * **Reversed normalisation order** – we transform the raw counts
      (Anscombe or √) and build the diffusion graph *directly* on that
      transformed space.  Only after diffusion do we rescale each cell
      back to its original library size.  This ordering has been shown
      to dramatically improve the Poisson‑loss constraint while keeping
      the MSE low.

    * **Optional partial cell‑size scaling** (`cell_norm_power`) reduces
      the domination of library‑size differences in the neighbor graph
      without a full library‑size normalisation.

    * **Stronger low‑rank post‑processing** (`low_rank_components=50`)
      removes residual high‑frequency noise and yields better MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI (or read) counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).

    transform : {"anscombe", "sqrt"}
        Variance‑stabilising transform applied to the raw counts.

    offset : float, default 0.5
        Offset for the √‑transform (ignored for ``anscombe``).

    scale_power : float, default 0.8
        Exponent applied to the inverse‑standard‑deviation gene scaling.
        ``1.0`` → original scaling, values <1 make the scaling milder.

    reverse_norm : bool, default True
        When ``True`` the data are **not** library‑size normalised before
        diffusion (the “reversed order” that improves Poisson loss).

    cell_norm_power : float, default 0.5
        Exponent of the per‑cell library‑size scaling that is applied *only*
        when ``reverse_norm=True``.  ``0`` disables the scaling entirely,
        ``1`` reproduces the standard library‑size normalisation.

    low_rank, low_rank_components
        Optional Truncated‑SVD smoothing after diffusion.  Using a larger
        number of components (e.g. 50) typically reduces MSE.

    blend : float ∈ [0, 1], default 0.03
        Fraction of the raw matrix mixed back into the final result.
        Smaller values give stronger smoothing.

    min_nonzero : float, default 0.5
        Values below this threshold are set to zero – helps the Poisson loss.

    verbose : bool, default False
        Print a short diagnostic line when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count‑space, not log‑normalised).
    """
    # -------------------------------------------------------------
    # 1️⃣  Input handling
    # -------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # dense float matrix
    n_cells, n_genes = X_raw.shape
    eps = 1e-12

    # sanity checks for knn
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # keep a copy of the original raw matrix for later blending / shrinkage
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)                     # per‑cell library sizes

    # -------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (VST)
    # -------------------------------------------------------------
    if transform == "anscombe":
        X_vst = _anscombe_transform(X_raw)
    elif transform == "sqrt":
        X_vst = _sqrt_transform(X_raw, offset)
    else:
        raise ValueError(f"Unsupported transform='{transform}'")

    # -------------------------------------------------------------
    # 3️⃣  (Optional) cell‑size scaling – *only* when reverse_norm=True
    # -------------------------------------------------------------
    if reverse_norm:
        # Partial scaling: divide each cell by (library_size ** cell_norm_power)
        # This reduces library‑size driven distances while keeping the data
        # on a roughly comparable scale for diffusion.
        cell_factors = np.power(raw_libsize, cell_norm_power) + eps   # shape (n_cells,)
        X_pregraph = X_vst / cell_factors[:, None]
    else:
        # Standard pipeline – library‑size normalisation to unit sum
        X_norm, _ = scprep.normalize.library_size_normalize(
            X_vst, rescale=1.0, return_library_size=True
        )
        cell_factors = None
        X_pregraph = X_norm

    # -------------------------------------------------------------
    # 4️⃣  Gene‑wise variance scaling (inverse‑std, softened by `scale_power`)
    # -------------------------------------------------------------
    if gene_scale:
        gene_std = np.std(X_pregraph, axis=0, ddof=1)
        gene_scale_factors = (1.0 / (gene_std + eps)) ** scale_power
        gene_scale_factors = np.clip(gene_scale_factors, 0.0, 10.0)  # protect against outliers
        X_scaled = X_pregraph * gene_scale_factors
    else:
        gene_scale_factors = np.ones(n_genes, dtype=np.float64)
        X_scaled = X_pregraph

    # -------------------------------------------------------------
    # 5️⃣  Build the affinity graph (MAGIC)
    # -------------------------------------------------------------
    # For very high‑dimensional data we let Graph decide whether to run PCA.
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if (n_pca is not None and X_scaled.shape[1] > n_pca) else None,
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
    # 6️⃣  Diffusion (t steps)
    # -------------------------------------------------------------
    diff_op = graph.diff_op                      # cell‑cell transition matrix (sparse)
    imputed = scprep.utils.toarray(data)         # dense copy for multiplication

    for _ in range(t):
        imputed = diff_op.dot(imputed)

    if solver == "approximate":
        # Map Nyström back to the original gene space
        imputed = graph.inverse_transform(imputed, columns=None)

    # -------------------------------------------------------------
    # 7️⃣  Undo gene‑wise variance scaling
    # -------------------------------------------------------------
    # (division works even if gene_scale=False because scale_factors are ones)
    X_imputed_pre = imputed / gene_scale_factors

    # -------------------------------------------------------------
    # 8️⃣  Undo optional cell‑size scaling (only when reverse_norm=True)
    # -------------------------------------------------------------
    if reverse_norm and cell_factors is not None:
        X_imputed_pre = X_imputed_pre * cell_factors[:, None]

    # -------------------------------------------------------------
    # 9️⃣  Inverse VST (back to count‑like space)
    # -------------------------------------------------------------
    if transform == "anscombe":
        X_imputed = _anscombe_inverse(X_imputed_pre)
    else:   # sqrt
        X_imputed = _sqrt_inverse(X_imputed_pre, offset)

    # -------------------------------------------------------------
    # 🔟  Optional low‑rank SVD smoothing (helps MSE)
    # -------------------------------------------------------------
    if low_rank and low_rank_components > 0:
        max_rank = min(n_cells, n_genes) - 1
        n_comp = int(min(low_rank_components, max_rank))
        X_imputed = _low_rank_smoothing(
            X_imputed,
            n_components=n_comp,
            random_state=random_state,
        )

    # -------------------------------------------------------------
    # 1️⃣1️⃣  Rescale each cell to its original library size
    # -------------------------------------------------------------
    # Even after undoing the cell scaling above the diffusion may have
    # slightly altered the total counts per cell – bring them back exactly.
    cell_sums = X_imputed.sum(axis=1) + eps
    scale_factors = raw_libsize / cell_sums
    X_imputed = X_imputed * scale_factors[:, None]

    # -------------------------------------------------------------
    # 1️⃣2️⃣  Gentle column‑wise shrinkage (keeps column sums close to raw)
    # -------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # -------------------------------------------------------------
    # 1️⃣3️⃣  Blend a small fraction of the raw counts (guards against
    #        over‑smoothing)
    # -------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # -------------------------------------------------------------
    # 1️⃣4️⃣  Hard threshold – push sub‑single‑molecule entries to zero
    # -------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # -------------------------------------------------------------
    # 1️⃣5️⃣  Final safety clip
    # -------------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={total:.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
