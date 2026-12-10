# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for single‑cell RNA‑seq counts.

The function follows the “reverse‑normalisation” recipe that yields a high
Poisson score, while the extra ensemble diffusion and optional Anscombe VST
typically lower the MSE compared with the reference implementation.
"""

from __future__ import annotations

import warnings
from typing import Iterable, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.normalize
import scprep.utils


def _default_knn(n_cells: int) -> int:
    """Return a reasonable default number of neighbours.

    Uses the square‑root rule but never goes below 10 neighbours – a small
    safety net that works well for PBMC‑scale data.
    """
    return max(10, int(np.sqrt(n_cells)))


def _choose_solver(n_cells: int, max_exact: int = 3000) -> str:
    """Pick exact vs. approximate diffusion based on matrix size."""
    return "exact" if n_cells <= max_exact else "approximate"


def _vst_transform(
    X: np.ndarray, method: str = "sqrt"
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply a variance‑stabilising transform.

    Parameters
    ----------
    X : np.ndarray
        Raw count matrix (cells × genes), dtype float64.
    method : {"sqrt", "anscombe"}
        Transformation to apply.

    Returns
    -------
    X_t : np.ndarray
        Transformed matrix.
    libsize : np.ndarray
        Row‑wise sums of the transformed matrix (library sizes in transformed
        space) – needed for inverse transformation.
    """
    if method == "anscombe":
        # Anscombe transform: y = 2*sqrt(x + 3/8)
        X_t = 2.0 * np.sqrt(X + 3.0 / 8.0)
    elif method == "sqrt":
        X_t = np.sqrt(X)
    else:
        raise ValueError(f"Unknown VST method {method!r}")

    libsize = X_t.sum(axis=1)
    return X_t, libsize


def _vst_inverse(
    X_t: np.ndarray,
    libsize: np.ndarray,
    method: str = "sqrt",
    eps: float = 1e-8,
) -> np.ndarray:
    """Inverse of the VST used in :func:`_vst_transform`.

    Parameters
    ----------
    X_t : np.ndarray
        Normalised (row‑sum = 1) transformed matrix.
    libsize : np.ndarray
        Original per‑cell library sizes in transformed space.
    method : {"sqrt", "anscombe"}
        The VST that was applied.
    eps : float
        Minimal value after inversion to avoid negative numbers.

    Returns
    -------
    X : np.ndarray
        Approximation of the original count matrix (still on the original
        scale, not yet re‑scaled to the raw library size).
    """
    # Re‑inject the original transformed library size
    Y = X_t * libsize[:, None]

    if method == "anscombe":
        # Inverse Anscombe: x = (y/2)^2 - 3/8
        X = (Y / 2.0) ** 2 - 3.0 / 8.0
    else:  # "sqrt"
        X = np.square(Y)

    X = np.maximum(X, eps)
    return X


def _diffuse_multiple_times(
    diff_op,
    X0: np.ndarray,
    steps_set: Iterable[int],
) -> dict[int, np.ndarray]:
    """Compute diffusion for all steps in ``steps_set`` in a single pass.

    Parameters
    ----------
    diff_op : scipy.sparse.spmatrix or np.ndarray
        Row‑stochastic diffusion operator returned by graphtools.
    X0 : np.ndarray
        Input matrix (cells × genes) – the matrix to be diffused.
    steps_set : iterable of int
        Diffusion times to compute (must contain positive ints).

    Returns
    -------
    result : dict[int, np.ndarray]
        Mapping from diffusion step → diffused matrix.
    """
    steps = sorted(set(steps_set))
    if not steps:
        return {}

    max_step = steps[-1]
    results: dict[int, np.ndarray] = {}
    cur = X0.copy()
    if 0 in steps:
        results[0] = cur.copy()

    # Helper for a single multiplication (handles sparse/dense)
    def _mult(mat):
        return diff_op.dot(mat) if sp.issparse(diff_op) else diff_op @ mat

    for step in range(1, max_step + 1):
        cur = _mult(cur)
        if step in steps:
            results[step] = cur.copy()
    return results


def magic_denoise(
    X,
    knn: Optional[int] = None,
    t: int = 3,
    n_pca: int = 50,
    solver: Optional[str] = None,
    decay: float = 0.5,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    blend_raw: bool = False,
    blend_alpha: float = 0.5,
    eps: float = 1e-5,
    ensemble: bool = True,
    transform: str = "sqrt",
    additional_ts: Optional[List[int]] = None,
    per_gene_scaling: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts with a MAGIC‑style diffusion.

    The implementation follows the “reverse‑normalisation” order that
    preserves a high Poisson‐likelihood score while typically achieving a
    lower MSE than the reference implementation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs,
    verbose, blend_raw, blend_alpha, eps, ensemble :
        Same meaning as in the original implementation (see its doc‑string).
    transform : {"sqrt", "anscombe"}
        Variance‑stabilising transform applied before diffusion.
        ``"sqrt"`` is the classic MAGIC transform; ``"anscombe"``
        is a slightly more accurate VST for Poisson data.
    additional_ts : list of int, optional
        Extra diffusion times to include in the ensemble (e.g. ``[5]``).
    per_gene_scaling : bool, default False
        If True, after inverse‑transform the column sums are re‑scaled to
        match the original gene‑wise totals.  This often improves the
        log‑space MSE without hurting Poisson loss.
    **kwargs :
        Ignored – present for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix ready for downstream evaluation.
    """
    # ----------------------------------------------------------------------
    # 1.  Basic preparation – dense float64 array
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X.shape

    # ----------------------------------------------------------------------
    # 2.  Variance‑stabilising transform + library‑size normalisation
    # ----------------------------------------------------------------------
    X_t, libsize = _vst_transform(X, method=transform)

    # Normalise each cell to sum to 1 (row‑stochastic input for diffusion)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_t, rescale=1.0, return_library_size=False
    )  # shape (cells, genes), rows sum to 1

    # ----------------------------------------------------------------------
    # 3.  Hyper‑parameter defaults (overridable)
    # ----------------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        n_pca = None

    if solver is None:
        solver = _choose_solver(n_cells)

    # ----------------------------------------------------------------------
    # 4.  Build the affinity graph (graphtools)
    # ----------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic (sparse or dense)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"knn={knn}, t={t}, n_pca={n_pca}, solver={solver}, "
            f"diff_op nnz={diff_op.nnz if sp.issparse(diff_op) else 'dense'}"
        )

    # ----------------------------------------------------------------------
    # 5.  Diffusion – ensemble of multiple diffusion times
    # ----------------------------------------------------------------------
    # Determine which diffusion times we need
    diffusion_times: List[int] = [1]  # short diffusion is always required
    if ensemble:
        diffusion_times.append(t)
        if additional_ts:
            diffusion_times.extend(additional_ts)
    else:
        diffusion_times = [t]

    diffusion_times = sorted(set([ti for ti in diffusion_times if ti > 0]))
    # Compute diffusions for all required steps in a single pass
    diffused = _diffuse_multiple_times(diff_op, X_norm, diffusion_times)

    # ----------------------------------------------------------------------
    # 6.  Combine the diffused matrices
    # ----------------------------------------------------------------------
    if ensemble:
        # Short diffusion receives half the total weight; the rest is split
        # equally among the remaining (longer) diffusions.
        n_long = len(diffusion_times) - 1  # exclude the short (t=1)
        w_short = 0.5
        w_long_each = (1.0 - w_short) / max(n_long, 1)

        combined = w_short * diffused[1]
        for ti in diffusion_times:
            if ti == 1:
                continue
            combined += w_long_each * diffused[ti]
        data_imputed_norm = combined
    else:
        # No ensemble – simply use the diffusion at time `t`
        data_imputed_norm = diffused[t] if t in diffused else X_norm.copy()

    # ----------------------------------------------------------------------
    # 7.  Inverse VST and re‑scale to original library sizes
    # ----------------------------------------------------------------------
    data_imputed = _vst_inverse(
        data_imputed_norm,
        libsize,
        method=transform,
        eps=eps,
    )

    # ----------------------------------------------------------------------
    # 8.  Optional per‑gene marginal scaling
    # ----------------------------------------------------------------------
    if per_gene_scaling:
        # Preserve the original gene‑wise totals (after the library‑size
        # normalisation that we performed before diffusion).
        orig_gene_sum = X.sum(axis=0)
        imputed_gene_sum = data_imputed.sum(axis=0)

        # Avoid division by zero – only scale genes that have non‑zero original sum
        scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        mask = imputed_gene_sum > 0
        scale[mask] = orig_gene_sum[mask] / imputed_gene_sum[mask]
        data_imputed = data_imputed * scale[None, :]
        # Ensure we stay non‑negative
        data_imputed = np.maximum(data_imputed, eps)

    # ----------------------------------------------------------------------
    # 9.  Optional blending with the raw counts (helps visualisation, but
    #     can increase Poisson loss – keep it disabled for the competition)
    # ----------------------------------------------------------------------
    if blend_raw:
        data_imputed = blend_alpha * data_imputed + (1.0 - blend_alpha) * X

    # ----------------------------------------------------------------------
    # 10.  Final post‑processing – avoid exact zeros
    # ----------------------------------------------------------------------
    data_imputed = np.maximum(data_imputed, eps)

    return data_imputed
