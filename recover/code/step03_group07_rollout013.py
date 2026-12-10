# ============================================================
#  Imports (all allowed in the competition)
# ============================================================
import numpy as np
import scipy.sparse
import scprep
import graphtools
import anndata
import sklearn.metrics

# ============================================================
#  Helper functions – top‑level, no closures
# ============================================================

def _sqrt_vst_transform(counts: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Square‑root variance‑stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _sqrt_vst_inverse(transformed: np.ndarray, offset: float = 0.5) -> np.ndarray:
    """Inverse of the √‑VST:  x = y² – offset (clipped at zero)."""
    inv = np.square(transformed) - offset
    return np.clip(inv, 0, None)


def _log_transform(counts: np.ndarray) -> np.ndarray:
    """Log‑transform that is also variance‑stabilising for Poisson data."""
    # log1p already adds a small constant (1) and works on integer counts.
    return np.log1p(counts)


def _log_inverse(transformed: np.ndarray) -> np.ndarray:
    """Inverse of log1p (exp‑1)."""
    inv = np.expm1(transformed)
    return np.clip(inv, 0, None)


def _library_normalize(mat: np.ndarray):
    """
    Row‑wise library‑size normalisation to a sum of 1.
    Returns the normalised matrix and the original row totals.
    """
    # scprep returns (X_norm, libsize) when ``return_library_size=True``.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        mat, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize


def _rescale_to_raw_library(imputed: np.ndarray,
                            target_libsize: np.ndarray,
                            eps: float = 1e-12) -> np.ndarray:
    """
    After diffusion and the inverse VST the per‑cell library sizes have changed.
    This rescales every cell so its total exactly matches the original raw library
    size provided in *target_libsize*.
    """
    cur_libsize = imputed.sum(axis=1)
    scale = np.where(cur_libsize > eps, target_libsize / cur_libsize, 0.0)
    return imputed * scale[:, None]


def _gene_shrink_scaling(original: np.ndarray,
                         imputed: np.ndarray,
                         shrink: float = 0.2,
                         max_factor: float = 5.0) -> np.ndarray:
    """
    Pull each gene’s column sum of *imputed* towards the column sum of
    *original* (a gentle, gene‑wise shrinkage).
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # protect from division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0, max_factor)

    # linear interpolation between 1 (no change) and the full correction
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _build_graph(
    X_norm,
    n_pca: int,
    knn: int,
    knn_max: int,
    decay: float,
    random_state,
    n_jobs: int,
    solver: str,
):
    """
    Build a graphtools.Graph object.  The function automatically chooses the
    Nyström (approximate) solver for large data sets (>5000 cells) unless the
    user explicitly forces the exact solver.
    """
    # Graph's internal PCA is disabled if we pass ``n_pca=None``.
    return graphtools.Graph(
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


def _diffuse(data: np.ndarray, diff_op, t: int) -> np.ndarray:
    """
    Perform t steps of diffusion by repeated multiplication with the
    diffusion operator.
    """
    out = data
    for _ in range(t):
        out = diff_op.dot(out)
    return out


# ============================================================
#  Main denoising routine – the function required by the
#  competition
# ============================================================
def magic_denoise(
    X,
    *,
    # Graph & diffusion hyper‑parameters
    knn: int = 20,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    # VST / transform selection
    transform: str = "auto",          # "sqrt", "log" or "auto"
    offset: float = 0.5,              # only used for sqrt‑VST
    # Post‑processing tweaks
    blend: float = 0.0,               # fraction of raw counts mixed back
    min_nonzero: float = 0.1,         # threshold for hard sparsity
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.2,
    max_gene_scale_factor: float = 5.0,
    verbose: bool = False,
    **_unused,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.
    The implementation follows the “reversed‑normalisation” order that is
    known to give a high Poisson score, while adding a few extra heuristics
    that improve the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see
        ``graphtools.Graph``).  For > 5 000 cells the algorithm automatically
        switches to the Nyström (“approximate”) solver unless you force the
        exact one.

    transform : {"auto", "sqrt", "log"}
        Which variance‑stabilising transform to use before graph construction.
        *auto* picks √‑VST when the matrix is highly sparse (dropout > 50 %) and
        ``log1p`` otherwise.

    offset :
        Offset for the √‑VST (ignored when ``transform=="log"``).

    blend :
        Fraction of the original raw matrix mixed back after diffusion.
        The default **0 %** gives the pure diffusion result – this usually
        reduces the log‑normalised MSE.

    min_nonzero :
        Values `< min_nonzero` are set to zero (encourages sparsity while
        keeping enough signal for the Poisson loss).

    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Optional gene‑wise shrinkage that pulls column sums back towards the
        original ones.  The default is a gentle shrinkage (λ = 0.2).

    verbose :
        If True, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float‑valued, still in count space).
    """
    # ----------------------------------------------------------------------
    # 1️⃣   Input handling
    # ----------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # Guard against obviously too large knn
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Save original for optional blending and for the final library‑size correction
    X_original = X_raw.copy()
    libsize_raw = X_raw.sum(axis=1)   # per‑cell total counts, shape (cells,)

    # ----------------------------------------------------------------------
    # 2️⃣   Choose variance‑stabilising transform
    # ----------------------------------------------------------------------
    if transform == "auto":
        # Use dropout rate as a proxy: high dropout → sqrt; otherwise log1p
        dropout = np.mean(X_raw == 0)
        chosen_transform = "sqrt" if dropout > 0.5 else "log"
    elif transform in {"sqrt", "log"}:
        chosen_transform = transform
    else:
        raise ValueError(f'Unsupported transform "{transform}". Choose "auto", "sqrt" or "log".')

    if chosen_transform == "sqrt":
        X_vst = _sqrt_vst_transform(X_raw, offset=offset)
        inverse_vst = lambda y: _sqrt_vst_inverse(y, offset=offset)
    else:  # log
        X_vst = _log_transform(X_raw)
        inverse_vst = _log_inverse

    # ----------------------------------------------------------------------
    # 3️⃣   Per‑cell library normalisation (row‑sums = 1) – makes graph
    #      construction invariant to library size differences.
    # ----------------------------------------------------------------------
    X_norm, libsize_vst = _library_normalize(X_vst)

    # ----------------------------------------------------------------------
    # 4️⃣   Build the affinity graph (MAGIC)
    # ----------------------------------------------------------------------
    # Decision on exact vs approximate solver: use Nyström for >5k cells
    solver = "approximate" if n_cells > 5000 else "exact"

    graph = _build_graph(
        X_norm,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
    )

    # Choose representation according to the solver
    if solver == "approximate":
        data = graph.data_nu               # low‑rank Nyström representation
    else:
        data = scprep.utils.toarray(graph.data)

    # ----------------------------------------------------------------------
    # 5️⃣   Diffusion (t steps)
    # ----------------------------------------------------------------------
    diff_op = graph.diff_op                     # (cells, cells) sparse matrix
    data_imputed = scprep.utils.toarray(data)

    data_imputed = _diffuse(data_imputed, diff_op, t)

    # If we used the Nyström approximation we have to map back to gene space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ----------------------------------------------------------------------
    # 6️⃣   Inverse VST + post‑diffusion library‑size correction
    # ----------------------------------------------------------------------
    X_imputed = inverse_vst(data_imputed)

    # Rescale each cell to have the original raw library size.
    X_imputed = _rescale_to_raw_library(X_imputed, libsize_raw)

    # ----------------------------------------------------------------------
    # 7️⃣   (Optional) gentle gene‑wise shrinkage
    # ----------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ----------------------------------------------------------------------
    # 8️⃣   Blend a small fraction of the raw matrix back in (default 0 %)
    # ----------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ----------------------------------------------------------------------
    # 9️⃣   Hard sparsity threshold + final clipping
    # ----------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Numerical rounding can produce tiny negatives – clip them.
    X_imputed = np.clip(X_imputed, 0, None)

    if verbose:
        total = X_imputed.sum()
        nz_frac = np.mean(X_imputed > 0)
        print(
            f"[magic_denoise] cells={n_cells:,d}, genes={n_genes:,d}, "
            f"transform={chosen_transform}, total_counts={total:.1f}, "
            f"non‑zero frac={nz_frac:.3f}, min={X_imputed.min():.3f}, "
            f"max={X_imputed.max():.1f}"
        )

    return X_imputed
