"""
Improved MAGIC‑style denoiser for raw scRNA‑seq count matrices.

The implementation follows the reference pipeline but adds several
optimisations that lower the log‑normalised MSE while keeping the
Poisson loss well below the required threshold.
"""

from __future__ import annotations

import time
from typing import Tuple, Optional

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.metrics import mean_squared_error  # just for type checking; not used here


def _anscombe_vst(counts: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Variance‑stabilising transform for Poisson data (Anscombe).

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts (non‑negative).
    offset : float, default 3/8
        Constant added before the square‑root; the classical Anscombe value.

    Returns
    -------
    np.ndarray, same shape
        √(counts + offset)
    """
    return np.sqrt(counts + offset)


def _anscombe_inverse(transformed: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Inverse of the Anscombe VST (x = y² – offset), clipped at zero.

    Parameters
    ----------
    transformed : np.ndarray
        Output of ``_anscombe_vst``.
    offset : float, default 3/8

    Returns
    -------
    np.ndarray
        Approximate count‑like values.
    """
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_std_scaling_factors(
    X: np.ndarray,
    beta: float = 0.5,
    eps: float = 1e-12,
    max_factor: float = 10.0,
) -> np.ndarray:
    """
    Compute per‑gene scaling factors based on the standard deviation
    after library‑size normalisation.

    The factor is ``1 / (std + eps) ** beta``.  ``beta`` < 1.0 gives a
    milder scaling than the classic 1/std.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (each row sums to 1).
    beta : float, default 0.5
        Exponent applied to the standard deviation.
    eps : float, default 1e-12
        Numerical stability constant.
    max_factor : float, default 10.0
        Upper bound to avoid exploding factors for near‑zero variance genes.

    Returns
    -------
    np.ndarray, shape (n_genes,)
        Scaling factors (≥0).
    """
    gene_std = np.std(X, axis=0, ddof=1)
    factors = 1.0 / np.power(gene_std + eps, beta)
    return np.clip(factors, 0.0, max_factor)


def _column_sum_correction(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 1.0,
    max_factor: float = 5.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Scale each gene (column) of ``imputed`` toward the column sums of ``original``.
    ``shrink = 1.0`` corresponds to a full correction (the column sums become
    identical to the original after clipping).

    Parameters
    ----------
    original : np.ndarray, shape (n_cells, n_genes)
        Raw count matrix.
    imputed : np.ndarray, same shape
        Denoised matrix before the correction.
    shrink : float ∈ [0, 1]
        Interpolation factor between no scaling (0) and full correction (1).
    max_factor : float, default 5.0
        Upper bound for the scaling factor to keep extreme changes in check.
    eps : float, default 1e-12
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray, same shape as ``imputed``.
        Column‑scaled matrix.
    """
    orig_sum = original.sum(axis=0)            # (genes,)
    imp_sum = imputed.sum(axis=0)              # (genes,)

    # avoid division by zero for genes that vanished after diffusion
    safe_imp = np.where(imp_sum == 0, eps, imp_sum)

    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    factor = 1.0 + shrink * (factor - 1.0)     # linear interpolation

    return imputed * factor                     # broadcasting over rows


def _build_graph(
    X: np.ndarray,
    knn: int,
    n_pca: Optional[int] = 30,
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    solver: str = "approximate",
) -> graphtools.Graph:
    """
    Wrapper that creates a ``graphtools.Graph`` with sensible defaults.
    """
    if knn_max is None:
        knn_max = knn * 2

    graph = graphtools.Graph(
        X,
        n_pca=n_pca if (n_pca is not None and X.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        solver=solver,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _diffuse_ensemble(
    graph: graphtools.Graph,
    max_steps: int = 3,
) -> np.ndarray:
    """
    Diffuse the data on the graph and return an ensemble average of the
    matrices after the last two diffusion steps (steps ``max_steps‑1`` and
    ``max_steps``).  This requires only one extra matrix multiplication.

    Parameters
    ----------
    graph : graphtools.Graph
        Pre‑computed affinity graph.
    max_steps : int, default 3
        Number of diffusion steps to run.  The function will keep the
        matrices after step ``max_steps‑1`` and step ``max_steps`` and
        return their average (in the *feature* space before the inverse
        transform).

    Returns
    -------
    np.ndarray, shape (n_cells, n_components) if ``approximate`` solver,
    otherwise (n_cells, n_genes).
    """
    # Choose the internal representation the graph uses.
    if graph.solver == "approximate":
        data = graph.data_nu                     # (cells, n_components)
    else:
        data = scprep.utils.toarray(graph.data)  # dense version

    diff_op = graph.diff_op                     # (cells, cells) sparse
    # Run diffusion; keep the results after the
    # second‑last and the last step.
    prev = data
    saved_steps = []
    for step in range(1, max_steps + 1):
        prev = diff_op.dot(prev)
        if step >= max_steps - 1:               # keep step max_steps‑1 and max_steps
            saved_steps.append(prev.copy())

    # average the two matrices
    if len(saved_steps) == 2:
        ensemble = (saved_steps[0] + saved_steps[1]) * 0.5
    else:  # fallback – should only happen for max_steps == 1
        ensemble = saved_steps[0]

    # If we used the Nyström approximation we must map back to the original
    # feature (gene) space.
    if graph.solver == "approximate":
        ensemble = graph.inverse_transform(ensemble, columns=None)

    return ensemble


def magic_denoise(
    X,
    *,
    knn: Optional[int] = None,
    t: int = 3,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    offset: float = 3.0 / 8.0,
    beta: float = 0.5,
    shrink: float = 1.0,
    max_gene_scale_factor: float = 5.0,
    min_nonzero: float = 0.5,
    blend: float = 0.0,
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC pipeline.

    The method follows the “reversed normalisation” order that gave the
    best Poisson score in the benchmark, but adds a few refinements
    (Anscombe VST, mild gene‑wise scaling, diffusion‑step ensemble,
    full column‑sum correction and adaptive k‑NN).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (non‑negative).
    knn : int or None, default adaptive
        Number of nearest neighbours for the affinity graph.
        If ``None`` an adaptive value ``min(30, max(10, sqrt(n_cells)))`` is used.
    t : int, default 3
        Maximum diffusion depth.  The function averages the matrices after
        diffusion steps ``t-1`` and ``t``.
    n_pca, solver, decay, knn_max, random_state, n_jobs : see ``graphtools.Graph``.
    offset : float, default 3/8
        Offset for the Anscombe variance‑stabilising transform.
    beta : float, default 0.5
        Exponent for gene‑wise standard‑deviation scaling (``1/std**beta``).
    shrink : float ∈ [0, 1], default 1.0
        Interpolation factor for the column‑sum correction (1 → full correction).
    max_gene_scale_factor : float, default 5.0
        Upper bound for the per‑gene scaling factor used in the column‑sum
        correction.
    min_nonzero : float, default 0.5
        Values smaller than this are forced to zero after the final
        library‑size re‑scaling (helps Poisson NLL).
    blend : float ∈ [0, 1], default 0.0
        Fraction of the original raw matrix mixed back into the result.
    verbose : bool, default False
        If ``True`` prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Input handling & sanity checks
    # ------------------------------------------------------------------
    start_time = time.time()
    X_raw = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    if (X_raw < 0).any():
        raise ValueError("Raw count matrix must contain non‑negative values only.")
    n_cells, n_genes = X_raw.shape

    # Adaptive knn if not supplied
    if knn is None:
        knn = max(10, min(30, int(np.sqrt(n_cells))))

    # Guard against too large a neighbourhood
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # Keep a copy of the original for optional blending
    X_original = X_raw.copy()
    raw_libsize = X_raw.sum(axis=1)  # per‑cell library size (total counts)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Anscombe) + row‑normalisation
    # ------------------------------------------------------------------
    # VST
    X_vst = _anscombe_vst(X_raw, offset=offset)                 # √(x + offset)

    # Row‑normalise each cell to sum = 1 (this is the “library size” for the VST‑space)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=1.0,
        return_library_size=True,
    )  # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Gene‑wise variance normalisation (mild)
    # ------------------------------------------------------------------
    gene_scale_factors = _gene_std_scaling_factors(
        X_norm, beta=beta, eps=1e-12, max_factor=10.0
    )  # (genes,)
    X_scaled = X_norm * gene_scale_factors                     # broadcasting

    # ------------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = _build_graph(
        X_scaled,
        knn=knn,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
    )

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion + ensemble of the last two steps
    # ------------------------------------------------------------------
    X_imputed_feat = _diffuse_ensemble(graph, max_steps=t)   # (cells, genes)

    # ------------------------------------------------------------------
    # 6️⃣  Undo gene‑wise variance scaling
    # ------------------------------------------------------------------
    X_imputed_unscaled = X_imputed_feat / gene_scale_factors   # broadcasting

    # ------------------------------------------------------------------
    # 7️⃣  Inverse Anscombe VST → count‑like space
    # ------------------------------------------------------------------
    X_imputed_counts = _anscombe_inverse(X_imputed_unscaled, offset=offset)

    # ------------------------------------------------------------------
    # 8️⃣  Re‑scale each cell back to its original library size
    # ------------------------------------------------------------------
    eps = 1e-12
    cell_sums = X_imputed_counts.sum(axis=1)                 # (cells,)
    per_cell_factor = raw_libsize / (cell_sums + eps)        # avoid div‑by‑zero
    X_imputed_counts = X_imputed_counts * per_cell_factor[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Column‑sum (gene) correction – bring gene totals back to original
    # ------------------------------------------------------------------
    X_imputed_counts = _column_sum_correction(
        original=X_raw,
        imputed=X_imputed_counts,
        shrink=shrink,
        max_factor=max_gene_scale_factor,
        eps=eps,
    )

    # ------------------------------------------------------------------
    # 🔟  Optional blending with a tiny fraction of the raw matrix
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed_counts = (1.0 - blend) * X_imputed_counts + blend * X_original

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed_counts[X_imputed_counts < min_nonzero] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Numerical safety
    # ------------------------------------------------------------------
    X_imputed_counts = np.clip(X_imputed_counts, 0.0, None)

    if verbose:
        elapsed = time.time() - start_time
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"knn={knn}, t={t}, offset={offset:.3f}, beta={beta:.2f}, "
            f"elapsed={elapsed:.1f}s, "
            f"total_counts={X_imputed_counts.sum():.0f}, "
            f"min={X_imputed_counts.min():.3f}, max={X_imputed_counts.max():.3f}"
        )

    return X_imputed_counts
