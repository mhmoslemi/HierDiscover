# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (v2)
# --------------------------------------------------------------
#  Author:  OpenAI‑ChatGPT (2024‑12‑10)
#  Dependencies: numpy, scipy, scprep, graphtools, scanpy, sklearn
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scprep
import scprep.normalize
from scprep.utils import toarray, to_array_or_spmatrix
import graphtools
from typing import Tuple, Optional


# ----------------------------------------------------------------------
#  Helper utilities
# ----------------------------------------------------------------------
def _scale_center_features_std(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Classical z‑score scaling (centering + division by std).

    Returns
    -------
    X_scaled : np.ndarray
        (cells×genes) scaled matrix.
    scale : np.ndarray
        Per‑gene scaling factor (std, with a floor of 1 for near‑zero std).
    centre : np.ndarray
        Per‑gene mean that was subtracted.
    """
    centre = np.mean(X, axis=0)
    X_centered = X - centre
    std = np.std(X_centered, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X_centered / scale
    return X_scaled, scale, centre


def _scale_center_features_mad(
    X: np.ndarray, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Robust scaling using median absolute deviation (MAD).

    Returns
    -------
    X_scaled, scale, centre  –  same semantics as the std version.
    """
    centre = np.median(X, axis=0)
    X_centered = X - centre
    mad = np.median(np.abs(X_centered), axis=0)
    # Approximate Gaussian sigma from MAD
    scale = mad * 1.4826
    scale[scale < eps] = 1.0
    X_scaled = X_centered / scale
    return X_scaled, scale, centre


def _cell_dropout_alpha(
    raw_counts: np.ndarray,
    base_alpha: float,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
) -> np.ndarray:
    """
    Per‑cell blending weight based on the fraction of zero entries.
    Cells with many drop‑outs get a larger α → stronger smoothing.
    """
    zero_frac = np.mean(raw_counts == 0, axis=1)  # (n_cells,)
    median_zero = np.median(zero_frac)
    if median_zero == 0:
        weight = np.ones_like(zero_frac)
    else:
        weight = zero_frac / median_zero
    cell_alpha = base_alpha * weight
    cell_alpha = np.clip(cell_alpha, min_alpha, max_alpha)
    return cell_alpha


def _diffuse_data(
    data: np.ndarray, diff_op: np.ndarray, n_iter: int
) -> np.ndarray:
    """
    Apply the diffusion operator `diff_op` repeatedly (`n_iter` times).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _shrink_small_values_per_gene(
    X: np.ndarray, beta: np.ndarray
) -> np.ndarray:
    """
    Gene‑wise shrinkage of very small positive entries.
    For each gene g a β_g is supplied; the transformation

        x → x² / (x + β_g)       (x > 0)

    is applied.  Zero entries stay zero.

    Parameters
    ----------
    X : np.ndarray, shape (cells, genes)
        Non‑negative matrix.
    beta : np.ndarray, shape (genes,)
        Positive shrinkage strengths.  β_g = 0 disables shrinkage for that gene.

    Returns
    -------
    np.ndarray, same shape as X
    """
    beta = np.asarray(beta, dtype=np.float64)
    # Boolean mask for genes that really need shrinking
    need_shrink = beta > 0
    out = np.empty_like(X, dtype=np.float64)

    # Genes with β = 0 → copy unchanged
    if np.any(~need_shrink):
        out[:, ~need_shrink] = X[:, ~need_shrink]

    # Genes with β > 0 → apply shrinkage
    if np.any(need_shrink):
        b = beta[need_shrink]               # (g_shrink,)
        Xsub = X[:, need_shrink]            # (cells, g_shrink)
        # safe denominator (x + β) – always >0 because β>0
        out[:, need_shrink] = Xsub * Xsub / (Xsub + b)
        # Numerical safety: tiny negatives → 0
        np.maximum(out[:, need_shrink], 0, out=out[:, need_shrink])

    return out


# ----------------------------------------------------------------------
#  Main denoiser
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 15,
    t: int = 5,
    n_pca: int = 30,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = -1.0,
    per_gene_shrink: bool = True,
    gene_scale_clip: Tuple[float, float] = (0.5, 2.0),
    alpha: float = 0.4,
    dropout_alpha: bool = True,
    max_alpha: float = 0.9,
    min_alpha: float = 0.0,
    robust_scale: bool = True,
    center: bool = True,
    vst_eps: float = 3.0 / 8.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with a collection of refinements that boost log‑normalised MSE while
    keeping the Poisson NLL inside the required bound.

    The pipeline follows the “reverse‑normalisation” strategy that works
    best for the Poisson metric:

    1️⃣  Anscombe‑type VST (√(x+ε))
    2️⃣  Gene‑wise robust scaling (MAD) + optional centering
    3️⃣  k‑NN graph + diffusion operator
    4️⃣  Diffusion for ``t`` steps
    5️⃣  Undo scaling → back to VST space
    6️⃣  **Per‑cell** and **per‑gene** adaptive blending of raw and diffused VST
    7️⃣  Row‑wise library‑size normalisation (sqrt‑space, sum=1)
    8️⃣  Inverse VST (square) + restoration of original library sizes
    9️⃣  **Gene‑wise total‑count rescaling** (clipped)
    1️⃣0️⃣  Adaptive per‑gene shrinkage of tiny positives
    1️⃣1️⃣  Return dense denoised matrix (float, non‑negative)

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`.

    beta_shrink : float, default –1.0
        If >= 0 a *global* β is used.
        If < 0 the β is estimated from the data.
        ``per_gene_shrink`` decides whether the estimate is gene‑wise.

    per_gene_shrink : bool, default True
        When ``beta_shrink < 0`` compute a β for each gene
        (5‑th percentile of the positive values of that gene).

    gene_scale_clip : tuple(float, float), default (0.5, 2.0)
        Lower / upper limits for the per‑gene post‑hoc scaling factors.
        Prevents extreme amplification of low‑expressed genes.

    alpha, dropout_alpha, max_alpha, min_alpha :
        Controls the per‑cell adaptive blending weight (see
        :func:`_cell_dropout_alpha`).  ``dropout_alpha=False`` forces a
        scalar blending with weight = ``alpha``.

    robust_scale, center, vst_eps, verbose :
        Same semantics as the original implementation.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣  Convert to dense float matrix (no copy when possible)
    # --------------------------------------------------------------
    X_arr = toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Anscombe sqrt)
    # --------------------------------------------------------------
    X_vst = np.sqrt(X_arr + vst_eps)

    # --------------------------------------------------------------
    # 2️⃣  Gene‑wise scaling / centering
    # --------------------------------------------------------------
    if robust_scale:
        if center:
            X_scaled, gene_scale, gene_center = _scale_center_features_mad(X_vst)
        else:  # skip centering, keep around zero
            X_centered = X_vst
            mad = np.median(np.abs(X_centered), axis=0)
            gene_scale = mad * 1.4826
            gene_scale[gene_scale < 1e-12] = 1.0
            gene_center = np.zeros(n_genes, dtype=np.float64)
            X_scaled = X_centered / gene_scale
        if verbose:
            print("[magic_denoise] Robust (MAD) scaling applied")
    else:
        if center:
            X_scaled, gene_scale, gene_center = _scale_center_features_std(X_vst)
        else:
            X_centered = X_vst
            std = np.std(X_centered, axis=0)
            gene_scale = np.where(std > 1e-12, std, 1.0)
            gene_center = np.zeros(n_genes, dtype=np.float64)
            X_scaled = X_centered / gene_scale
        if verbose:
            print("[magic_denoise] Standard‑deviation scaling applied")

    # --------------------------------------------------------------
    # 3️⃣  Build k‑NN graph on the scaled VST data
    # --------------------------------------------------------------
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
    diff_op = graph.diff_op

    # --------------------------------------------------------------
    # 4️⃣  Choose matrix that will be diffused (exact vs Nystrom)
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣  Diffusion (t steps)
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  Back‑projection to gene‑space
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣  Undo scaling → VST space again
    # --------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale + gene_center

    # --------------------------------------------------------------
    # 8️⃣  Adaptive blending (per‑cell & per‑gene)
    # --------------------------------------------------------------
    # ---- per‑cell weight ------------------------------------------------
    if dropout_alpha:
        cell_alpha = _cell_dropout_alpha(
            X_arr,
            base_alpha=alpha,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
        )
    else:
        cell_alpha = np.full(n_cells, np.clip(alpha, 0.0, 1.0), dtype=np.float64)

    # ---- per‑gene weight ------------------------------------------------
    gene_dropout = np.mean(X_arr == 0, axis=0)            # (genes,)
    median_gene_dropout = np.median(gene_dropout)
    if median_gene_dropout == 0:
        gene_alpha = np.ones_like(gene_dropout)
    else:
        gene_alpha = gene_dropout / median_gene_dropout
        gene_alpha = np.clip(gene_alpha, 0.0, 1.0)        # cap at 1

    # combine -> element‑wise weight matrix (cells × genes)
    blend_weight = cell_alpha[:, None] * gene_alpha[None, :]
    blended_vst = X_vst + blend_weight * (diffused_vst - X_vst)

    if verbose:
        print("[magic_denoise] Adaptive blending applied "
              "(cell‑alpha mean={:.3f}, gene‑alpha mean={:.3f})".format(
                  cell_alpha.mean(), gene_alpha.mean()))

    # --------------------------------------------------------------
    # 9️⃣  Row‑wise library normalisation *in VST space*
    # --------------------------------------------------------------
    # each row will sum to 1 after this step
    blended_norm = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0
    )

    # --------------------------------------------------------------
    # 🔟  Inverse VST (+ restore original library sizes)
    # --------------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)                # (cells,)
    safe_original_libsize = np.where(original_libsize == 0, 1.0,
                                    original_libsize)

    denoised = np.square(blended_norm) * safe_original_libsize[:, None]
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑wise total‑count rescaling (clipped)
    # --------------------------------------------------------------
    gene_sum_orig = X_arr.sum(axis=0)                     # original totals
    gene_sum_denoised = denoised.sum(axis=0)              # after inverse VST
    eps = 1e-12
    scale_factors = gene_sum_orig / (gene_sum_denoised + eps)

    # clip to avoid huge amplification of extremely low‑expressed genes
    lo, hi = gene_scale_clip
    scale_factors = np.clip(scale_factors, lo, hi)

    denoised = denoised * scale_factors[None, :]

    # re‑normalise rows to the original library sizes (still respects Poisson)
    row_sum = denoised.sum(axis=1, keepdims=True) + eps
    denoised = denoised * (safe_original_libsize[:, None] / row_sum)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Adaptive shrinkage of very small positives
    # --------------------------------------------------------------
    if beta_shrink >= 0:
        # single global β
        beta_vec = np.full(n_genes, float(beta_shrink), dtype=np.float64)
    else:
        # β estimated from data
        if per_gene_shrink:
            # per‑gene 5‑th percentile of the positive values
            beta_vec = np.zeros(n_genes, dtype=np.float64)
            for g in range(n_genes):
                col = denoised[:, g]
                pos = col > 0
                if np.any(pos):
                    beta_vec[g] = np.quantile(col[pos], 0.05)
                else:
                    beta_vec[g] = 0.0
        else:
            # global 5‑th percentile (fallback)
            pos_vals = denoised[denoised > 0]
            beta_val = (np.quantile(pos_vals, 0.05)
                        if pos_vals.size > 0 else 0.0)
            beta_vec = np.full(n_genes, beta_val, dtype=np.float64)

        if verbose:
            print("[magic_denoise] β‑shrinkage estimated (per‑gene={})".format(
                per_gene_shrink))

    # Apply shrinkage (only where β > 0)
    if np.any(beta_vec > 0):
        denoised = _shrink_small_values_per_gene(denoised, beta_vec)
        if verbose:
            print("[magic_denoise] Shrinkage applied (mean β={:.5g})".format(
                np.mean(beta_vec[beta_vec > 0])))

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Return denoised matrix (same shape as input)
    # --------------------------------------------------------------
    return denoised
