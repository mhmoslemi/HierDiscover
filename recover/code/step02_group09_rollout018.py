# -----------------------------------------------------------
#  Improved MAGIC‑style denoiser (reverse‑normalisation)
# -----------------------------------------------------------

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import warnings
import warnings
from typing import Optional, Tuple


def _default_knn(n_cells: int) -> int:
    """Square‑root rule for a sensible k‑NN size."""
    return max(5, int(np.sqrt(n_cells)))


def _choose_solver(n_cells: int, max_exact: int = 3000) -> str:
    """Exact dense diffusion for modest data sets, otherwise approximate."""
    return "exact" if n_cells <= max_exact else "approximate"


def _select_hvgs(x_norm: np.ndarray, n_hvg: int) -> np.ndarray:
    """
    Select the `n_hvg` most variable genes using a simple dispersion metric
    (variance / mean) computed on the sqrt‑normalised data.
    """
    gene_means = x_norm.mean(axis=0)
    gene_vars = x_norm.var(axis=0)

    dispersion = np.where(gene_means > 0, gene_vars / gene_means, 0.0)

    n_genes = dispersion.shape[0]
    if n_hvg >= n_genes:
        return np.arange(n_genes)

    top_idx = np.argpartition(dispersion, -n_hvg)[-n_hvg:]
    top_idx = top_idx[np.argsort(dispersion[top_idx])[::-1]]
    return top_idx


def _apply_diffusion(diff_op, mat: np.ndarray, steps: int) -> np.ndarray:
    """Repeatedly multiply ``mat`` by ``diff_op`` `steps` times."""
    if steps <= 0:
        return mat
    out = mat
    for _ in range(steps):
        if sp.issparse(diff_op):
            out = diff_op.dot(out)
        else:
            out = diff_op @ out
    return out


def magic_denoise(
    X,
    knn: Optional[int] = None,
    t: int = 2,
    n_pca: Optional[int] = 50,
    solver: Optional[str] = None,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    n_hvg: int = 2000,
    blend_raw: bool = False,
    blend_alpha: float = 0.5,
    eps: float = 1e-5,
    ensemble: bool = True,
    gene_rescale: bool = True,
    max_gene_factor: float = 3.0,
    min_gene_factor: float = 0.3,
    random_state=None,
    n_jobs: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts with a MAGIC‑style diffusion that
    respects the “reverse‑normalisation” order required for a good Poisson
    loss.  The implementation improves on the reference version by
    * scaling each cell back to its original total UMI count after the inverse
      variance‑stabilising transform,
    * removing the raw‑signal component from the ensemble (which only adds
      noise),
    * using a slightly less aggressive diffusion depth (t = 2) by default,
    * applying per‑gene rescaling **after** the per‑cell scaling,
    * handling zero‑rows/columns safely.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI count matrix.
    knn, t, n_pca, solver, decay, knn_max, n_hvg : as in the original
        implementation (see doc‑string above).
    blend_raw, blend_alpha : optional blending of the denoised matrix with the
        original raw counts (kept off for best Poisson performance).
    eps : float, default 1e‑5
        Minimal value after the inverse VST to avoid exact zeros.
    ensemble : bool, default True
        Combine a short (t = 1) and a long (t = user) diffusion.
    gene_rescale : bool, default True
        After per‑cell scaling, optionally match each gene’s column sum to the
        original total (clipped to ``[min_gene_factor, max_gene_factor]``).
    random_state, n_jobs, verbose : passed to ``graphtools.Graph``.
    **kwargs
        Ignored – present only for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float matrix ready for downstream evaluation.
    """

    # ------------------------------------------------------------------
    # 1. Input handling – dense float64 matrix
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X.shape

    # ------------------------------------------------------------------
    # 2. Preserve per‑cell library sizes (raw UMIs) – used later
    # ------------------------------------------------------------------
    cell_libsize = X.sum(axis=1)                     # shape (cells,)

    # ------------------------------------------------------------------
    # 3. Variance‑stabilising transform (square‑root) and
    #    row‑normalisation in sqrt‑space
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X)

    # Normalise rows to sum to 1 (probability vector per cell)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )   # X_norm.shape == X.shape, each row sums to 1

    # ------------------------------------------------------------------
    # 4. Hyper‑parameter defaults
    # ------------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        n_pca = None  # skip PCA if it would be larger than the gene set

    if solver is None:
        solver = _choose_solver(n_cells)   # for API compatibility only

    # ------------------------------------------------------------------
    # 5. Build the affinity graph on HVGs (if requested)
    # ------------------------------------------------------------------
    if n_hvg is not None and n_hvg < n_genes:
        hvgs = _select_hvgs(X_norm, n_hvg)
        X_graph = X_norm[:, hvgs]
    else:
        X_graph = X_norm

    # graphtools handles optional PCA internally
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic (sparse or dense)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"knn={knn}, t={t}, n_pca={n_pca}, solver={solver}, "
            f"diff_op nnz={diff_op.nnz}"
        )

    # ------------------------------------------------------------------
    # 6. Diffusion (short + long, optional ensemble)
    # ------------------------------------------------------------------
    # Data to diffuse – the *full* sqrt‑normalised matrix (all genes)
    data_full = X_norm

    short = _apply_diffusion(diff_op, data_full, steps=1)
    long = _apply_diffusion(diff_op, data_full, steps=t)

    if ensemble:
        # No raw component – it only re‑introduces noise.
        w_short, w_long = 0.5, 0.5
        data_imputed = w_short * short + w_long * long
    else:
        data_imputed = long

    # ------------------------------------------------------------------
    # 7. Inverse VST (square) → obtain a *pseudo‑count* matrix
    # ------------------------------------------------------------------
    data_imputed = np.square(data_imputed)

    # ------------------------------------------------------------------
    # 8. Rescale each cell back to its **original total UMI count**
    # ------------------------------------------------------------------
    row_sum = data_imputed.sum(axis=1)                     # (cells,)
    # Avoid division by zero – if a row is all zeros keep it zero.
    with np.errstate(divide="ignore", invalid="ignore"):
        scale_factors = np.divide(
            cell_libsize,
            row_sum,
            out=np.zeros_like(cell_libsize),
            where=row_sum > 0,
        )   # (cells,)

    data_imputed = data_imputed * scale_factors[:, None]

    # ------------------------------------------------------------------
    # 9. Optional per‑gene rescaling to match original column sums
    # ------------------------------------------------------------------
    if gene_rescale:
        col_sum_orig = X.sum(axis=0)          # original column sums
        col_sum_imp = data_imputed.sum(axis=0)

        safe_imp = np.where(col_sum_imp > 0, col_sum_imp, 1.0)
        gene_factor = col_sum_orig / safe_imp
        gene_factor = np.clip(gene_factor, min_gene_factor, max_gene_factor)

        data_imputed = data_imputed * gene_factor   # broadcast over rows

    # ------------------------------------------------------------------
    # 10. Post‑processing – avoid exact zeros and optional raw blending
    # ------------------------------------------------------------------
    data_imputed = np.maximum(data_imputed, eps)   # small floor for Poisson NLL

    if blend_raw:
        # Linear blend with the original raw counts (both in count space)
        data_imputed = blend_alpha * data_imputed + (1.0 - blend_alpha) * X
        data_imputed = np.maximum(data_imputed, eps)

    # ------------------------------------------------------------------
    # 11. Return dense ndarray with the same shape as the input
    # ------------------------------------------------------------------
    return np.asarray(data_imputed)
