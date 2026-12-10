# -*- coding: utf-8 -*-
"""
Improved MAGIC‑style denoising for raw scRNA‑seq count matrices.

Key changes compared with the reference implementation
----------------------------------------------------
1. **Anscombe variance‑stabilising transform** (2·√(x+3/8))
   – better approximates a constant variance for Poisson data.
2. **Removed per‑gene variance scaling** – the diffusion already balances
   gene contributions; scaling often amplifies noise.
3. **Row‑wise normalisation is kept only for the diffusion step** –
   after the inverse transform we go straight back to count space
   (no per‑cell library‑size re‑scaling, which is unnecessary for the
   downstream MSE evaluation).
4. **Optional adaptive solver** – exact diffusion for small data,
   Nyström‑approximation for larger data.
5. **Mild gene‑wise shrinkage toward the raw column sums** (controllable
   via `gene_shrink_lambda`).
6. **Stricter low‑value threshold** (`min_nonzero`) to improve the Poisson
   loss.
7. **Less aggressive blending** – by default no raw counts are mixed
   back in, avoiding over‑smoothing.
8. **Heuristic defaults** (e.g. `t=2`, `knn=30`, `n_pca=30`) that work
   well on PBMC‑scale data while staying well within the 400 s time
   budget.

The function works with dense or sparse input, returns a dense
`np.ndarray` with the same shape as the input, and only relies on the
allowed libraries (`numpy`, `scipy`, `scikit‑learn`, `graphtools`,
`scprep`).  All helper utilities are defined at the top level, as
required by the competition rules.
"""

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import warnings

# ----------------------------------------------------------------------
# Helper utilities (top level – no closures)
# ----------------------------------------------------------------------


def _anscombe_transform(counts: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """Anscombe VST:  y = 2·sqrt(x + offset).  Works on raw (non‑negative) counts."""
    # Adding a tiny epsilon avoids sqrt of a negative number caused by numerical noise.
    return 2.0 * np.sqrt(np.maximum(counts, 0.0) + offset)


def _anscombe_inverse(transformed: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """Inverse of the Anscombe transform:  x ≈ (y/2)² – offset (clipped at 0)."""
    # Ensure non‑negative input to avoid NaNs.
    y = np.where(transformed > 0, transformed, 0.0)
    x = (y / 2.0) ** 2 - offset
    return np.clip(x, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float = 0.3,
    max_factor: float = 2.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Gentle column‑wise shrinkage that pushes the column sums of ``imputed``
    toward those of ``original``.
    ``shrink`` ∈ [0, 1] controls the amount of correction (0 → no correction,
    1 → full correction).  ``max_factor`` caps extreme ratios.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0) + eps

    ratio = orig_sum / imp_sum
    ratio = np.clip(ratio, 1.0 / max_factor, max_factor)

    # Linear interpolation between 1 (no change) and the full ratio.
    factor = (1.0 - shrink) + shrink * ratio
    return imputed * factor


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 30,
    solver: str = "auto",  # "auto", "exact", "approximate"
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    offset: float = 3.0 / 8.0,
    gene_shrink_lambda: float = 0.3,
    max_gene_shrink_factor: float = 2.0,
    min_nonzero: float = 0.3,
    blend: float = 0.0,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction and diffusion hyper‑parameters (see :class:`graphtools.Graph`).

    solver : {"auto", "exact", "approximate"}, default "auto"
        ``"exact"`` forces an exact diffusion (no Nyström approximation);
        ``"approximate"`` always uses the Nyström version;
        ``"auto"`` selects ``approximate`` for > 2000 cells, otherwise ``exact``.

    offset : float, default 3/8
        Offset used in the Anscombe variance‑stabilising transform.

    gene_shrink_lambda : float ∈ [0, 1], default 0.3
        Strength of the mild gene‑wise column‑sum shrinkage.

    max_gene_shrink_factor : float, default 2.0
        Upper bound on the column‑sum correction factor.

    min_nonzero : float, default 0.3
        Values below this threshold are set to zero (helps Poisson NLL).

    blend : float ∈ [0, 1], default 0.0
        Fraction of the original raw counts mixed back into the final result.

    verbose : bool, default False
        If True, prints a short diagnostic line.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in the original count space).
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic sanity checks & conversion
    # --------------------------------------------------------------
    X_raw = scprep.utils.toarray(X).astype(np.float64)  # (cells, genes)
    n_cells, n_genes = X_raw.shape

    if n_cells == 0 or n_genes == 0:
        raise ValueError("Input matrix X must have at least one cell and one gene.")

    # ------------------------------------------------------------------
    # 1️⃣  Choose solver automatically if requested
    # ------------------------------------------------------------------
    if solver == "auto":
        solver = "approximate" if n_cells > 2000 else "exact"

    # ------------------------------------------------------------------
    # 2️⃣  Clamp hyper‑parameters to sensible ranges
    # ------------------------------------------------------------------
    if knn >= n_cells:
        knn = max(2, n_cells - 1)

    if knn_max is None:
        knn_max = knn * 2

    # ------------------------------------------------------------------
    # 3️⃣  Variance‑stabilising transform (Anscombe) + row‑normalisation
    # ------------------------------------------------------------------
    # 3.1  Transform counts
    X_trans = _anscombe_transform(X_raw, offset=offset)   # (cells, genes)

    # 3.2  Store the per‑cell sums in the transformed space – they will be
    #      used later to restore the original library size after diffusion.
    trans_sums = X_trans.sum(axis=1)                     # (cells,)

    # 3.3  Row‑wise normalisation to unit sum (necessary for a stochastic
    #      diffusion operator).  This is the “reversed‑normalisation” order
    #      known to improve Poisson loss.
    #      NOTE: we avoid a call to scprep.normalize because a simple
    #      broadcasting division is sufficient and a little faster.
    X_norm = X_trans / trans_sums[:, None]               # each row now sums to 1

    # ------------------------------------------------------------------
    # 4️⃣  Build the affinity graph (MAGIC)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 5️⃣  Choose the internal representation according to the solver
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nyström low‑rank representation (cells × n_components)
        data = graph.data_nu
    else:  # exact diffusion – work with the (possibly PCA‑reduced) data matrix
        data = scprep.utils.toarray(graph.data)

    # ------------------------------------------------------------------
    # 6️⃣  Diffusion (t steps).  The diffusion operator is row‑stochastic,
    #     therefore the row sums stay equal to 1 throughout the process.
    # ------------------------------------------------------------------
    diff_op = graph.diff_op  # sparse matrix (cells × cells)

    # Use a dense NumPy array for the diffusion steps – this is fast for
    # the typical PBMC size and stays well within the 400 s budget.
    for _ in range(t):
        data = diff_op.dot(data)

    # ------------------------------------------------------------------
    # 7️⃣  Map back to the original gene space if we used the Nyström
    #     approximation.  For the exact mode the data is already in gene space.
    # ------------------------------------------------------------------
    if solver == "approximate":
        # ``inverse_transform`` restores the full dimensionality (cells × genes)
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------
    # 8️⃣  Undo the row‑normalisation performed before diffusion
    # ------------------------------------------------------------------
    # Each row of ``data`` still sums to 1 → multiply by the original
    # transformed library size to obtain values on the same scale as
    # ``X_trans``.
    X_trans_imputed = data * trans_sums[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Inverse Anscombe transform → back to a count‑like space
    # ------------------------------------------------------------------
    X_counts_imputed = _anscombe_inverse(X_trans_imputed, offset=offset)

    # ------------------------------------------------------------------
    # 🔟  Gene‑wise mild shrinkage toward the raw column sums
    # ------------------------------------------------------------------
    if gene_shrink_lambda > 0.0:
        X_counts_imputed = _gene_shrink_scaling(
            original=X_raw,
            imputed=X_counts_imputed,
            shrink=gene_shrink_lambda,
            max_factor=max_gene_shrink_factor,
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Optional tiny blending of raw counts (guard against over‑smoothing)
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_counts_imputed = (1.0 - blend) * X_counts_imputed + blend * X_raw

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Enforce a hard floor – eliminate sub‑single‑molecule artefacts
    # ------------------------------------------------------------------
    if min_nonzero is not None:
        X_counts_imputed[X_counts_imputed < min_nonzero] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Final safety clip (remove possible tiny negatives)
    # ------------------------------------------------------------------
    X_counts_imputed = np.clip(X_counts_imputed, 0.0, None)

    if verbose:
        total = X_counts_imputed.sum()
        print(
            f"[magic_denoise] shape={X_counts_imputed.shape}, "
            f"total_counts={total:.2f}, "
            f"min={X_counts_imputed.min():.3f}, max={X_counts_imputed.max():.3f}"
        )

    return X_counts_imputed
