# ------------------------------------------------------------
#  Imports (all allowed in the competition)
# ------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools
import anndata
import sklearn.metrics
from typing import Optional, Union

# ------------------------------------------------------------
#  Helper functions – kept at module level (no closures)
# ------------------------------------------------------------

def _vst_transform(counts: np.ndarray, offset: float = 0.375) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data:
    √(x + offset).  The classical offset for Poisson is 3/8 ≈ 0.375.
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 0.375) -> np.ndarray:
    """
    Inverse of the Anscombe transform (approximate):
    x ≈ y² – offset, clipped at zero.
    """
    inv = np.square(transformed) - offset
    return np.clip(inv, 0.0, None)


def _rescale_to_raw_library(
    imputed: np.ndarray,
    target_libsize: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Rescale each cell so that its total equals the original library size.
    """
    cur_libsize = imputed.sum(axis=1)
    scale = np.where(cur_libsize > eps, target_libsize / cur_libsize, 0.0)
    return imputed * scale[:, None]


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 1.0,
    max_factor: float = 5.0,
) -> np.ndarray:
    """
    Pull each gene column of ``imputed`` toward the column sum of ``original``.
    ``shrink`` controls the interpolation strength (0 = no correction, 1 = full).
    """
    orig_sum = original.sum(axis=0)          # (genes,)
    imp_sum = imputed.sum(axis=0)            # (genes,)

    # avoid division by zero – a gene that vanished after imputation stays zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)

    # Linear interpolation between 1 (no change) and the full correction
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _compute_detection_blend(
    raw_counts: np.ndarray,
    base_blend: float = 0.02,
    extra_blend: float = 0.28,
) -> np.ndarray:
    """
    Compute a per‑gene blending weight that grows with the detection rate
    (fraction of cells where the gene is non‑zero).  The weight is the
    contribution of the *raw* matrix; the remainder comes from the imputed
    matrix.

    Parameters
    ----------
    raw_counts : np.ndarray
        Raw integer count matrix (cells × genes).
    base_blend, extra_blend : float
        Minimum blending weight and extra weight added proportionally to the
        detection rate (the result is capped at 1.0).

    Returns
    -------
    np.ndarray
        1‑D array of length ``n_genes`` with values in ``[0, 1]``.
    """
    detection = (raw_counts > 0).mean(axis=0)   # (genes,)
    blend = base_blend + extra_blend * detection
    blend = np.clip(blend, 0.0, 1.0)
    return blend


def _adaptive_hyperparameters(
    X: np.ndarray,
    *,
    knn: Optional[int],
    t: Optional[int],
    n_pca: Optional[int],
    solver: Optional[str],
) -> dict:
    """
    Choose sensible defaults for the graph / diffusion hyper‑parameters
    based on the size and sparsity of the input matrix.

    Returns a dictionary that can be unpacked directly into the call to
    ``graphtools.Graph``.
    """
    n_cells, n_genes = X.shape
    sparsity = (X == 0).mean()          # fraction of zero entries

    # ----- knn -------------------------------------------------
    if knn is None:
        # Small datasets: a bit denser graph; large datasets: modest knn.
        knn = max(5, min(30, int(np.sqrt(n_cells)) * 2))
        knn = min(knn, n_cells - 1)

    # ----- diffusion steps -------------------------------------
    if t is None:
        # More diffusion when the matrix is very sparse (lots of drop‑out).
        t = 2 if sparsity > 0.85 else 1

    # ----- PCA dimensionality ---------------------------------
    if n_pca is None:
        # Keep enough components to capture structure but never more than
        # the number of genes or cells.
        n_pca = min(100, n_genes, max(10, int(np.sqrt(n_cells))))

    # ----- solver ---------------------------------------------
    if solver is None:
        # Exact diffusion is fast enough for a few thousand cells;
        # for larger data we fall back to the Nyström approximation.
        solver = "exact" if n_cells <= 3000 else "approximate"

    # ----- other graph knobs -----------------------------------
    decay = 0.5          # more local affinity -> less over‑smoothing
    knn_max = knn * 2

    return {
        "knn": knn,
        "knn_max": knn_max,
        "decay": decay,
        "t": t,
        "n_pca": n_pca,
        "solver": solver,
    }


# ------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------
def magic_denoise(
    X,
    *,
    # hyper‑parameters (the user may override any of them)
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    solver: Optional[str] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 2,
    # VST
    offset: float = 0.375,
    # gene‑wise column‑sum scaling
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.9,
    max_gene_scale_factor: float = 3.0,
    # blending of raw & imputed
    base_blend: float = 0.02,
    extra_blend: float = 0.28,
    # hard sparsity threshold (helps Poisson loss)
    min_nonzero: float = 0.1,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced, fully
    self‑contained MAGIC pipeline.

    The implementation follows the “reversed‑normalisation” order that
    guarantees a high Poisson score, and adds a few data‑driven refinements:

    * Anscombe √‑VST (offset = 3⁄8) – optimal variance stabiliser for Poisson.
    * Adaptive graph construction (knn, diffusion steps, solver, PCA) based
      on dataset size and sparsity.
    * Slightly local affinity kernel (decay = 0.5).
    * Gene‑wise column‑sum shrinkage with a modest shrink factor (default 0.9)
      and a tighter max‑factor (default 3) to keep low‑expressed genes from
      exploding.
    * Detection‑rate‑aware blending of the raw matrix (larger raw weight for
      genes that are observed in many cells).
    * Lower hard‑threshold for tiny values (0.1) – enough to keep Poisson
      loss under the required bound while preserving signal for MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see
        ``graphtools.Graph``).  If left ``None`` they are chosen automatically.
    offset :
        Offset for the Anscombe √‑VST.  Default 0.375 (3⁄8).
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Controls the column‑sum correction after the inverse VST.
    base_blend, extra_blend :
        Detection‑rate‑based blending weights (see
        :func:`_compute_detection_blend`).
    min_nonzero :
        Values smaller than this are forced to zero (helps Poisson loss).
    verbose :
        If ``True`` prints a short diagnostic line.
    **_unused :
        Placeholder for future arguments – ignored.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, i.e. non‑negative
        floating point numbers).
    """
    # --------------------------------------------------------
    # 1️⃣  Input handling
    # --------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # dense float64
    n_cells, n_genes = X_raw.shape

    # Guard against pathological knn values
    if knn is not None and knn >= n_cells:
        knn = max(2, n_cells - 1)

    # Keep a copy of the original matrix for later blending
    X_original = X_raw.copy()

    # Original per‑cell library sizes – needed for the final rescaling step
    libsize_raw = X_raw.sum(axis=1)   # (cells,)

    # --------------------------------------------------------
    # 2️⃣  Choose (adaptive) graph hyper‑parameters
    # --------------------------------------------------------
    hp = _adaptive_hyperparameters(
        X_raw,
        knn=knn,
        t=t,
        n_pca=n_pca,
        solver=solver,
    )
    # unpack – we keep the user‑provided overrides if they exist
    knn = hp["knn"]
    knn_max = hp["knn_max"]
    decay = hp["decay"]
    t = hp["t"]
    n_pca = hp["n_pca"]
    solver = hp["solver"]

    # --------------------------------------------------------
    # 3️⃣  VST + per‑cell library normalisation (rows sum to 1)
    # --------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset=offset)   # √(x + offset)

    # Row‑wise normalisation makes the subsequent graph construction
    # invariant to library size.
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # rows now sum to 1

    # --------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
    # --------------------------------------------------------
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

    # Choose data representation according to the solver
    if solver == "approximate":
        # Nyström low‑rank representation
        data = graph.data_nu               # shape (cells, n_components)
    else:
        # Exact diffusion – use the full (already PCA‑reduced) data matrix
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # --------------------------------------------------------
    diff_op = graph.diff_op                     # (cells, cells) sparse matrix
    data_imputed = scprep.utils.toarray(data)   # dense (cells, comp)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # Transform back to the original gene space if Nyström was used
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # --------------------------------------------------------
    # 6️⃣  Inverse VST + per‑cell re‑scaling to raw library size
    # --------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset=offset)

    # Force each cell to have exactly the original library size (counts)
    X_imputed = _rescale_to_raw_library(X_imputed, libsize_raw)

    # --------------------------------------------------------
    # 7️⃣  Gene‑wise column‑sum shrinkage (partial correction)
    # --------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # --------------------------------------------------------
    # 8️⃣  Detection‑rate based blending of the raw matrix
    # --------------------------------------------------------
    gene_blend = _compute_detection_blend(
        raw_counts=X_original,
        base_blend=base_blend,
        extra_blend=extra_blend,
    )   # (genes,)

    # broadcasting over cells:   final = (1‑blend)·imputed + blend·raw
    X_imputed = X_imputed * (1.0 - gene_blend) + X_original * gene_blend

    # --------------------------------------------------------
    # 9️⃣  Hard sparsity threshold (helps Poisson loss)
    # --------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # --------------------------------------------------------
    # 🔚  Final sanity checks
    # --------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        total = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells:,d}, genes={n_genes:,d}, "
            f"total_counts={total:.1f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
