"""
magic_denoise – a fast, FLO‑friendly, reverse‑normalisation MAGIC implementation.

Key ideas
---------
1️⃣  √‑variance stabilisation (as in the original MAGIC) **after**
    library‑size normalisation – removes the huge library‑size bias that
    contaminates the k‑NN graph.

2️⃣  Optional robust (MAD) per‑gene scaling.

3️⃣  Exact diffusion for modest data sets, Nystrom‑approximation for
    larger data sets (chosen automatically).

4️⃣  Two adaptive blending weights:
      – per‑cell α based on the cell’s dropout fraction
      – per‑gene α based on the gene’s dropout fraction
   The final weight is the outer product of the two vectors and is
   clipped to ``[min_alpha, max_alpha]``.

5️⃣  A *piece‑wise* shrinkage of tiny positive values (instead of the
    global shrink taken from the original MAGIC).  Only values below
    ``beta`` are compressed, which keeps larger (biologically relevant)
    counts untouched and improves the Poisson loss.

All heavy work is done with NumPy / SciPy / graphtools, runs on ≤2 CPUs
and stays comfortably inside the 400 s budget.

The function signature follows the specification of the challenge.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from typing import Tuple, Optional

import scprep
import graphtools
import scprep
import scprep.utils
import scprep.normalize
import scanpy as sc

# ----------------------------------------------------------------------
# Helper utilities (all top‑level, no closures)
# ----------------------------------------------------------------------


def _shrink_small_values_piecewise(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving larger ones unchanged.

    For 0 < x < beta   →   x ↦ x²/(x+beta)
    For x ≥ beta       →   x unchanged
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – typical values 0.05–0.2.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = X.copy()
    mask = (X > 0) & (X < beta)
    out[mask] = (X[mask] * X[mask]) / (X[mask] + beta)
    return out


def _scale_features_std(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Unit‑variance scaling using the classical standard deviation.
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _scale_features_mad(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Unit‑variance scaling using the median‑absolute‑deviation (MAD),
    which is more robust to outliers.
    """
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    scale = mad * 1.4826                    # Gaussian → σ approximation
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply the diffusion operator ``diff_op`` repeatedly.
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _cell_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """
    Compute a per‑cell blending weight α from the cell‑wise dropout fraction.
    Cells with many zeros receive a larger α (more smoothing).

    Parameters
    ----------
    raw_counts : np.ndarray, shape (cells, genes)
        Original integer count matrix.
    base_alpha : float
        Global baseline α (0 ≤ α ≤ 1).
    max_alpha, min_alpha : float
        Hard limits for the per‑cell α.

    Returns
    -------
    np.ndarray, shape (cells,)
        Per‑cell α values.
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)            # (cells,)
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero                     # >1 for cells with more drop‑out
    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def _gene_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """
    Compute a per‑gene blending weight α from the gene‑wise dropout fraction.
    Genes with many zeros receive a larger α (more smoothing).

    Parameters
    ----------
    raw_counts : np.ndarray, shape (cells, genes)
    base_alpha : float
        Baseline α (shared with the cell‑wise version).
    max_alpha, min_alpha : float
        Limits for the per‑gene α.

    Returns
    -------
    np.ndarray, shape (genes,)
        Per‑gene α values.
    """
    zero_frac = np.mean(raw_counts == 0, axis=0)            # (genes,)
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero
    gene_alpha = base_alpha * weight
    gene_alpha = np.clip(gene_alpha, min_alpha, max_alpha)
    return gene_alpha


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "auto",               # "exact", "approximate" or "auto"
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    beta_shrink: float = -1.0,          # <0 → adaptive β
    alpha: float = 0.4,
    scale_features: bool = True,
    robust_scale: bool = False,
    dropout_alpha: bool = True,         # per‑cell adaptive α ?
    gene_dropout_alpha: bool = True,    # per‑gene adaptive α ?
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    shrink_beta_piecewise: bool = True, # use piece‑wise shrinkage
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a reverse‑normalisation
    MAGIC pipeline with several refinements that keep the Poisson loss
    high while improving the log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction hyper‑parameters forwarded to :class:`graphtools.Graph`.

    solver : str, default "auto"
        Diffusion solver – ``"exact"`` (full matrix), ``"approximate"``
        (Nystrom) or ``"auto"`` (exact for ≤3000 cells, otherwise approximate).

    beta_shrink : float, default -1.0
        If <0 the shrinkage parameter β is set to the 5‑th percentile of the
        positive denoised values (data‑driven).  If ≥0 it is used as a fixed
        value.

    alpha : float, default 0.4
        Baseline blending weight.  If ``dropout_alpha=False`` this scalar
        weight is used for every cell/gene.

    scale_features, robust_scale :
        Per‑gene scaling flags (standard‑deviation vs. MAD).

    dropout_alpha, gene_dropout_alpha :
        Whether to compute adaptive per‑cell and/or per‑gene blending
        weights from the dropout fractions.

    max_alpha, min_alpha :
        Hard limits for the adaptive blending weights.

    shrink_beta_piecewise : bool, default True
        Use the piece‑wise shrinkage (only values < β are compressed).

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix with the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense ``float64`` (no copy if already suitable)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] X shape =", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Original library sizes (needed for the final reverse normalisation)
    # ------------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)                 # (cells,)
    # safe version for divisions later
    safe_original_libsize = np.where(original_libsize == 0, 1.0, original_libsize)

    # ------------------------------------------------------------------
    # 2️⃣  Square‑root variance‑stabilising transform (no total‑count normalisation yet)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 3️⃣  Row‑normalise the √‑matrix (remove library‑size bias for the graph)
    # ------------------------------------------------------------------
    X_sqrt_norm, sqrt_row_sum = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # ``sqrt_row_sum`` holds the original row‑sums of X_sqrt (used later to undo this normalisation).

    # ------------------------------------------------------------------
    # 4️⃣  Optional per‑gene scaling (unit‑variance)
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _scale_features_mad(X_sqrt_norm)
            if verbose:
                print("[magic_denoise] Robust (MAD) gene scaling applied")
        else:
            X_scaled, gene_scale = _scale_features_std(X_sqrt_norm)
            if verbose:
                print("[magic_denoise] Standard‑deviation gene scaling applied")
    else:
        X_scaled = X_sqrt_norm
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 5️⃣  Build the k‑NN graph on the scaled √‑values
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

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
    diff_op = graph.diff_op                     # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 6️⃣  Choose diffusion solver
    # ------------------------------------------------------------------
    if solver == "auto":
        solver = "exact" if n_cells <= 3000 else "approximate"

    if solver == "approximate":
        # Nystrom approximation – the data are stored in the low‑dimensional space
        data = graph.data_nu
    else:
        # Exact – diffusion is performed directly on the (scaled) gene matrix
        data = graph.data

    # ------------------------------------------------------------------
    # 7️⃣  Diffuse ``t`` steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 8️⃣  Project back to gene space (only needed for the Nystrom case)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 9️⃣  Undo per‑gene scaling (back to √‑space) and undo the √‑row normalisation
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale                    # back to √‑units
    diffused_sqrt = diffused_sqrt * sqrt_row_sum[:, None]          # undo step‑3 normalisation

    # ------------------------------------------------------------------
    # 🔟  Adaptive blending (per‑cell and/or per‑gene α)
    # ------------------------------------------------------------------
    if dropout_alpha or gene_dropout_alpha:
        # --- per‑cell weight -------------------------------------------------
        if dropout_alpha:
            cell_alpha = _cell_dropout_alpha(
                X_arr,
                base_alpha=alpha,
                max_alpha=max_alpha,
                min_alpha=min_alpha,
            )
        else:
            cell_alpha = np.full(n_cells, alpha, dtype=np.float64)

        # --- per‑gene weight -------------------------------------------------
        if gene_dropout_alpha:
            gene_alpha = _gene_dropout_alpha(
                X_arr,
                base_alpha=alpha,
                max_alpha=max_alpha,
                min_alpha=min_alpha,
            )
        else:
            gene_alpha = np.ones(n_genes, dtype=np.float64)

        # combine → element‑wise weight matrix (cells × genes)
        weight = cell_alpha[:, None] * gene_alpha[None, :]
        weight = np.clip(weight, min_alpha, max_alpha)

        # linear blend in √‑space
        blended_sqrt = X_sqrt + weight * (diffused_sqrt - X_sqrt)
        if verbose:
            print("[magic_denoise] adaptive per‑cell / per‑gene blending applied")
    else:
        # simple scalar blending
        a = np.clip(alpha, 0.0, 1.0)
        blended_sqrt = (1.0 - a) * X_sqrt + a * diffused_sqrt
        if verbose:
            print(f"[magic_denoise] scalar blending (α={a:.3f})")

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Library‑size normalise the blended √‑matrix (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse √‑transform and restore the original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * safe_original_libsize[:, None]

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Shrink very small positive values (piece‑wise or global)
    # ------------------------------------------------------------------
    if beta_shrink < 0:
        # adaptive β = 5‑th percentile of the positive denoised entries
        pos = denoised[denoised > 0]
        if pos.size == 0:
            beta = 0.0
        else:
            beta = np.quantile(pos, 0.05)
        if verbose:
            print(f"[magic_denoise] adaptive β = {beta:.5g}")
    else:
        beta = float(beta_shrink)

    if beta > 0:
        if shrink_beta_piecewise:
            denoised = _shrink_small_values_piecewise(denoised, beta)
        else:
            # fall back to the original global shrinkage
            denoised = (denoised * denoised) / (denoised + beta)
        if verbose:
            print(f"[magic_denoise] applied shrinkage (β={beta:.5g})")

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final safety – enforce non‑negativity and original shape
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    return denoised
