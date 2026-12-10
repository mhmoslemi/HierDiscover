import time
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from typing import Optional, Union

# ----------------------------------------------------------------------
# Helper functions (top‑level – no closures)
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Anscombe‑style variance‑stabilising transform: √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the VST (x = y² – offset).  Result is clipped at zero."""
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Mild column‑wise scaling that pushes the column sums of ``imputed``
    towards those of ``original``.
    ``shrink`` ∈ [0, 1] interpolates between no scaling (0) and full correction (1).
    ``max_factor`` caps extreme multipliers.
    """
    if shrink <= 0.0:
        return imputed

    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)

    # interpolate towards 1.0
    factor = 1.0 + shrink * (factor - 1.0)
    return imputed * factor


def _robust_gene_scaling(
    X: np.ndarray,
    eps: float = 1e-12,
    clip_factor: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Center each gene, then robustly scale by the inverse standard deviation.
    Returns
    -------
    X_scaled : np.ndarray
        Centered & scaled data ready for graph construction.
    gene_means : np.ndarray
        Per‑gene means (to be added back after diffusion).
    gene_scales : np.ndarray
        Multiplicative factors to undo scaling.
    """
    gene_means = X.mean(axis=0)
    X_centered = X - gene_means  # broadcasting

    gene_std = np.std(X_centered, axis=0, ddof=1)
    # Robustly cap the std so that extremely low or high variances do not explode
    median_std = np.median(gene_std[gene_std > 0])
    lower = median_std / clip_factor
    upper = median_std * clip_factor
    gene_std_clipped = np.clip(gene_std, lower, upper)

    # Inverse‑std scaling (avoid division by zero)
    gene_scales = 1.0 / (gene_std_clipped + eps)

    X_scaled = X_centered * gene_scales  # broadcasting
    return X_scaled, gene_means, gene_scales


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # graph / diffusion hyper‑parameters
    knn: int = 30,
    t: int = 2,
    n_pca: Optional[int] = 50,
    solver: str = "auto",  # "auto", "approximate", "exact"
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    n_jobs: int = 1,
    # VST
    offset: float = 0.5,
    # post‑processing
    blend: float = 0.05,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.1,
    max_gene_scale_factor: float = 3.0,
    # internal switches
    center_gene: bool = True,
    verbose: bool = False,
) -> np.ndarray:
    """
    Improved MAGIC‑style denoising.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see `graphtools.Graph`).
    offset : float, default 0.5
        Offset for the variance‑stabilising √ transform.
    blend : float ∈ [0, 1], default 0.05
        Fraction of the original raw counts mixed back into the final result.
    min_nonzero : float, default 0.5
        Values below this threshold are set to zero after re‑scaling.
    gene_scale, gene_scale_lambda, max_gene_scale_factor :
        Gentle column‑wise shrinkage towards the raw column sums.
    center_gene : bool, default True
        Subtract per‑gene means before scaling (improves neighbor graph quality).
    verbose : bool, default False
        Print a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    start_time = time.time()

    # ------------------------------------------------------------------
    # 1️⃣  Load & sanity‑check the input
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # ensure knn is feasible
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Preserve original for optional blending
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)  # per‑cell library sizes

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + per‑cell library‑size normalisation
    # ------------------------------------------------------------------
    #   sqrt(x + offset)      →  variance ≈ constant
    X_vst = _vst_transform(X_raw, offset)  # (cells, genes)

    # Normalise each cell to have unit sum (the “library‑size” for the VST)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # still dense, shape (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Gene‑wise centering & robust scaling (optional)
    # ------------------------------------------------------------------
    if center_gene:
        X_scaled, gene_means, gene_scales = _robust_gene_scaling(X_norm, eps=1e-12)
    else:
        # only scale, no centering
        gene_means = np.zeros(n_genes)
        # use the same robust scaling as above but without centering
        _, _, gene_scales = _robust_gene_scaling(X_norm, eps=1e-12)
        X_scaled = X_norm * gene_scales

    # ------------------------------------------------------------------
    # 4️⃣  Graph construction (MAGIC)
    # ------------------------------------------------------------------
    # Choose PCA dimensionality – if n_pca is None or larger than features use all
    pca_dim = None
    if n_pca is not None and X_scaled.shape[1] > n_pca:
        pca_dim = n_pca

    # Solver selection – exact for modest data‑sets, Nyström otherwise
    if solver == "auto":
        # Heuristic: use exact if < 5000 cells, else approximate Nyström
        chosen_solver = "exact" if n_cells <= 5000 else "approximate"
    else:
        chosen_solver = solver

    graph = graphtools.Graph(
        X_scaled,
        n_pca=pca_dim,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
        # explicitly request the exact or approx representation
        solver=chosen_solver,
    )

    # Data to be diffused – dense representation for the matrix‑vector multiplies
    if chosen_solver == "approximate":
        diffusion_data = graph.data_nu  # low‑rank Nyström representation
    else:
        diffusion_data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op  # (cells, cells) – typically sparse
    data_imputed = scprep.utils.toarray(diffusion_data)

    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # Nyström case – map back to original feature space
    if chosen_solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 6️⃣  Undo gene‑wise scaling & centering
    # ------------------------------------------------------------------
    # Undo scaling (multiply by the original std) and then add the mean
    X_imputed_norm = data_imputed / gene_scales  # undo scaling
    X_imputed_norm = X_imputed_norm + gene_means  # undo centering

    # Small numerical glitches can produce negative VST values (because of centering)
    X_imputed_norm = np.maximum(X_imputed_norm, 0.0)

    # ------------------------------------------------------------------
    # 7️⃣  Inverse VST – back to a count‑like space
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(X_imputed_norm, offset)  # may be fractional

    # ------------------------------------------------------------------
    # 8️⃣  Re‑scale each cell to its original raw library size
    # ------------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed.sum(axis=1)
    scale_factors = raw_libsize / (cell_sums + eps)
    X_imputed = X_imputed * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Optional gentle gene‑wise shrinkage (prevents exploding column sums)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 🔟  Blend a tiny fraction of the raw counts (guards against over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – force sub‑single‑molecule entries to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # Final safety – eliminate negative values that could appear from rounding
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        elapsed = time.time() - start_time
        total_counts = X_imputed.sum()
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"elapsed={elapsed:.1f}s, total_counts={total_counts:.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
