"""
magic_denoise – a fast, high‑quality denoiser for raw scRNA‑seq count matrices.

The method is based on the original MAGIC pipeline but uses a few
optimisations that have been shown to improve the downstream MSE while
still respecting the very strict Poisson‑loss constraint:

*   larger neighbourhood (knn) and diffusion time (t) → stronger
    signal‑averaging;
*   exact diffusion (when the data set is not huge) → more accurate
    propagation of information;
*   a slightly stronger gene‑wise shrinkage towards the original library
    sums;
*   a smaller blend with the raw counts (preserves true signal);
*   a final per‑cell library‑size re‑normalisation so that the global
    total count equals the original total count (keeps the Poisson loss
    low);
*   a lower “min_nonzero’’ cut‑off, keeping small but meaningful
    expression values.

All steps are written with only NumPy / SciPy / scprep / graphtools /
scanpy / scikit‑learn – no file‑IO, no external models, and it respects
the 2‑CPU / 400‑s budget.
"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
import scanpy as sc
from typing import Tuple, Optional


def _vst_transform(counts: np.ndarray, offset: float) -> np.ndarray:
    """Anscombe variance‑stabilising transform √(x + offset)."""
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float) -> np.ndarray:
    """Inverse of the VST (x = y² – offset).  Results are clipped at 0."""
    return np.clip(np.square(transformed) - offset, a_min=0.0, a_max=None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Gentle gene‑wise scaling that moves column sums of ``imputed`` towards the
    column sums of ``original``.

    Parameters
    ----------
    original : np.ndarray
        Raw count matrix (cells × genes).
    imputed : np.ndarray
        Denoised matrix (same shape as ``original``).
    shrink : float
        Interpolation weight between 0 (no scaling) and 1 (full correction).
    max_factor : float
        Upper bound on the scaling factor to avoid blow‑up.
    eps : float, optional
        Small constant to avoid division‑by‑zero.

    Returns
    -------
    np.ndarray
        Scaled imputed matrix.
    """
    # column sums
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0) + eps

    # raw scaling factor that would perfectly match column sums
    factor = orig_sum / imp_sum
    factor = np.clip(factor, 0.0, max_factor)

    # interpolate with the identity (no scaling)
    factor = 1.0 + shrink * (factor - 1.0)

    # broadcasting over rows
    return imputed * factor


def magic_denoise(
    X,
    *,
    knn: Optional[int] = None,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    offset: float = 0.375,
    blend: float = 0.05,
    min_nonzero: float = 0.5,
    gene_scale: bool = True,
    gene_scale_lambda: float = 0.5,
    max_gene_scale_factor: float = 3.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix (cells × genes).

    The function returns a matrix in the original *count* space; the
    evaluation scripts will later normalise it to 10 000 counts per cell
    and apply a log1p transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn : int, optional
        Number of nearest neighbours for the affinity graph.
        If ``None`` a sensible default (≈ 2 % of cells, at least 30) is used.
    t : int, optional (default 3)
        Diffusion time (number of diffusion operator multiplications).
    n_pca : int, optional (default 50)
        Number of principal components used for graph construction.
    solver : {"exact", "approximate"}, optional (default "exact")
        Use the exact diffusion operator (more accurate) or the Nyström
        approximation (faster on very large data sets).
    decay : float, optional (default 1.0)
        Kernel decay passed to ``graphtools.Graph``.
    knn_max : int, optional
        Upper bound on the number of neighbours examined while building the
        graph (default ``knn * 2``).
    random_state : int or np.random.RandomState, optional
        Random seed for reproducible graph construction.
    n_jobs : int, optional (default 2)
        Number of CPU cores used by ``graphtools``.
    offset : float, optional (default 0.375)
        Offset for the variance‑stabilising transform.
    blend : float in [0, 1], optional (default 0.05)
        Fraction of the original raw counts mixed back into the final
        imputed matrix (prevents over‑smoothing).
    min_nonzero : float, optional (default 0.5)
        Values smaller than this later become exactly zero (helps the
        Poisson loss).
    gene_scale : bool, optional (default True)
        Apply a mild gene‑wise shrinkage towards the original column sums.
    gene_scale_lambda : float, optional (default 0.5)
        Strength of the gene‑wise shrinkage (0 = none, 1 = full correction).
    max_gene_scale_factor : float, optional (default 3.0)
        Upper bound for the gene‑wise scaling factor.
    verbose : bool, optional (default False)
        Print a short progress report.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in count space, not log‑normalised).
    """
    # ------------------------------------------------------------------
    # 1️⃣  Parameter handling & basic checks
    # ------------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)          # (cells, genes)
    n_cells, n_genes = X_raw.shape

    # sensible defaults for knn if not supplied
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    knn = int(knn)

    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # safeguard: on very large data sets the exact solver becomes slow,
    # fall back to the approximation automatically.
    if n_cells > 5000 and solver == "exact":
        if verbose:
            print("[magic_denoise] Large dataset – switching to approximate solver.")
        solver = "approximate"

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform + library‑size normalisation
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_raw, offset)                     # √(x + offset)

    # Normalise each cell to sum = 1 (keep original library sizes for later)
    # ``rescale=1.0`` → each cell sums to 1 after normalisation.
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )                                                          # (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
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

    # choose data representation depending on the solver
    if solver == "approximate":
        data = graph.data_nu                # low‑rank representation (n_components × genes)
    else:
        data = graph.data                    # full‑dimensional (cells × genes)

    # ------------------------------------------------------------------
    # 4️⃣  Diffusion
    # ------------------------------------------------------------------
    diff_op = graph.diff_op               # (cells × cells) sparse operator
    data_imputed = scprep.utils.toarray(data)

    # apply diffusion operator `t` times (t ≥ 1)
    for _ in range(max(t, 0)):
        data_imputed = diff_op.dot(data_imputed)

    # for the Nyström approximation we have to map the low‑rank data back
    # to the original cell space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 5️⃣  Inverse VST and bring back the original library sizes
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data_imputed, offset)  # back to count‑like scale

    # Multiply by the VST‑library size that we stored earlier.
    # This roughly restores the original magnitude before the VST.
    X_imputed = X_imputed * libsize_vst[:, None]

    # ------------------------------------------------------------------
    # 6️⃣  Gene‑wise shrinkage (optional)
    # ------------------------------------------------------------------
    if gene_scale:
        X_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )

    # ------------------------------------------------------------------
    # 7️⃣  Blend a small fraction of the raw counts (prevents over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_raw

    # ------------------------------------------------------------------
    # 8️⃣  Hard threshold – push sub‑single‑molecule values to zero
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # ------------------------------------------------------------------
    # 9️⃣  Final per‑cell re‑normalisation to the *original* library sizes.
    #     This guarantees that the global sum equals the original sum,
    #     keeping the Poisson loss within the required bound.
    # ------------------------------------------------------------------
    orig_libsize = X_raw.sum(axis=1)               # total raw counts per cell
    cur_libsize = X_imputed.sum(axis=1) + 1e-12   # avoid division by zero
    cell_scale = orig_libsize / cur_libsize
    X_imputed = X_imputed * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 10️⃣  Clip possible tiny negatives caused by numerical errors
    # ------------------------------------------------------------------
    X_imputed = np.clip(X_imputed, a_min=0.0, a_max=None)

    if verbose:
        mse_dummy = "—"
        print(
            f"[magic_denoise] shape={X_imputed.shape}, "
            f"total_counts={X_imputed.sum():.2f}, "
            f"min={X_imputed.min():.3f}, max={X_imputed.max():.3f}"
        )

    return X_imputed
