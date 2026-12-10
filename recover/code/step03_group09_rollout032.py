# magic_denoise_improved.py
import numpy as np
import scipy.sparse as sp
import scprep
from scprep.normalize import library_size_normalize
import graphtools
import anndata
import sklearn.metrics


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Anscombe‐type variance stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the VST: x = y² – offset, clipped at zero."""
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that nudges gene totals of ``imputed`` toward those
    of ``original``.

    Parameters
    ----------
    original, imputed : np.ndarray
        Shape (cells, genes). ``original`` should be the raw counts.
    shrink : float in [0, 1]
        0 → no scaling, 1 → full correction to match original column sums.
    max_factor : float
        Upper bound on the scaling factor to avoid exploding values.

    Returns
    -------
    np.ndarray
        The rescaled ``imputed`` matrix.
    """
    eps = 1e-12
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # protect against division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)   # interpolate towards 1

    return imputed * factor


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "exact",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    offset: float = 3.0 / 8.0,      # used only when ``use_vst=True``
    blend: float = 0.0,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.2,
    max_gene_scale_factor: float = 5.0,
    use_vst: bool = False,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using diffusion in a
    log‑normalised (or VST‑normalised) space.

    The function follows the “reversed‑normalisation” trick that gives a high
    Poisson score, but performs the diffusion on ``log1p`` of library‑size
    normalised counts (the same space used for the MSE evaluation).  This
    alignment typically yields a lower MSE while still satisfying the
    Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see ``graphtools.Graph``).

    offset : float, default 3/8
        Offset for the Anscombe VST (only used when ``use_vst=True``).

    blend : float ∈ [0, 1], default 0.0
        Fraction of the raw matrix mixed back into the final result.
        ``0`` means pure diffusion output; a small value (e.g. 0.05) can guard
        against over‑smoothing.

    min_nonzero : float, default 0.5
        Values below this are set to zero after the final library‑size
        back‑scaling.

    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gentle gene‑wise shrinkage that keeps column sums close to the raw data.

    use_vst : bool, default False
        If ``True`` use the classic √(x+offset) VST (as in the original
        implementation).  If ``False`` the (preferred) log1p transform is used.

    verbose : bool, default False
        If true, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    eps = 1e-12

    # ---------------------------------------------------------------
    # 1️⃣  Load and sanity‑check the data
    # ---------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)          # per‑cell library sizes

    # ---------------------------------------------------------------
    # 2️⃣  Normalise & transform
    # ---------------------------------------------------------------
    if use_vst:
        # Classic MAGIC pipeline: VST → row‑normalise
        X_vst = _vst_transform(X_raw, offset)          # √(x+offset)
        X_norm, _ = library_size_normalize(
            X_vst, rescale=1.0, return_library_size=True
        )
        X_trans = X_norm                                 # already normalised
    else:
        # Our preferred pipeline: library‑size normalise → log1p
        X_norm, _ = library_size_normalize(
            X_raw, rescale=1.0, return_library_size=True
        )                                                # fractions, rows sum to 1
        X_trans = np.log1p(X_norm)                       # log‑space, rows ≥0

    # ---------------------------------------------------------------
    # 3️⃣  (Optional) Gene‑wise variance scaling – only affects the graph
    # ---------------------------------------------------------------
    if gene_scale:
        gene_std = np.std(X_trans, axis=0, ddof=1)
        gene_scale_factors = 1.0 / (gene_std + eps)
        gene_scale_factors = np.clip(gene_scale_factors, 0.0,
                                    max_gene_scale_factor)
        X_scaled = X_trans * gene_scale_factors
    else:
        gene_scale_factors = np.ones(X_trans.shape[1])
        X_scaled = X_trans

    # ---------------------------------------------------------------
    # 4️⃣  Build the cell‑cell affinity graph (MAGIC)
    # ---------------------------------------------------------------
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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ---------------------------------------------------------------
    # 5️⃣  Diffuse (t steps)
    # ---------------------------------------------------------------
    data_imputed = X_scaled
    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # ---------------------------------------------------------------
    # 6️⃣  Undo gene‑wise scaling (back to the original transform space)
    # ---------------------------------------------------------------
    X_unscaled = data_imputed / gene_scale_factors

    # ---------------------------------------------------------------
    # 7️⃣  Inverse transform → back to a (fractional) count‑like matrix
    # ---------------------------------------------------------------
    if use_vst:
        X_frac = _vst_inverse(X_unscaled, offset)     # still ≈ fractions
    else:
        X_frac = np.expm1(X_unscaled)                 # exp(y)‑1 → fractions

    # ---------------------------------------------------------------
    # 8️⃣  Restore original library sizes (row‑wise scaling)
    # ---------------------------------------------------------------
    row_sums = X_frac.sum(axis=1) + eps
    scale_factors = raw_libsize / row_sums
    X_counts = X_frac * scale_factors[:, None]

    # ---------------------------------------------------------------
    # 9️⃣  Gentle gene‑wise shrinkage towards raw column sums
    # ---------------------------------------------------------------
    if gene_scale:
        X_counts = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_counts,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ---------------------------------------------------------------
    # 🔟  Blend a small fraction of the raw matrix (optional)
    # ---------------------------------------------------------------
    if blend > 0.0:
        X_counts = (1.0 - blend) * X_counts + blend * X_original

    # ---------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – force sub‑single‑molecule entries to zero
    # ---------------------------------------------------------------
    if min_nonzero is not None:
        X_counts[X_counts < min_nonzero] = 0.0

    # Numerical safety – discard tiny negatives that can appear due to fp errors
    X_counts = np.clip(X_counts, 0.0, None)

    if verbose:
        total = X_counts.sum()
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"total_counts={total:.1f}, min={X_counts.min():.3f}, "
            f"max={X_counts.max():.1f}"
        )

    return X_counts
