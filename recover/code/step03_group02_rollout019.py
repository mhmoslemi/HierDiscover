# ----------------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
#  ---------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scprep
import graphtools
from scipy import sparse


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller, which is essential for
    a low Poisson NLL.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data, diff_op, n_iter: int):
    """Repeatedly apply a row‑stochastic diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.40,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    follows the *reverse‑normalisation* recipe:

    1. √‑VST (variance stabilising transform) – no library‑size normalisation.
    2. Build the neighbour graph on the raw √‑values.
    3. Diffuse the √‑matrix (optionally with the Nystrom low‑rank trick).
    4. Linearly blend raw and diffused √‑values (α‑mixing).
    5. **Exact library‑size rescaling**:
       each cell’s total count after diffusion is forced to equal the original
       library size (instead of the previous √‑library scaling).
    6. Optional shrinkage of very small positive entries to sharpen Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.
    beta_shrink : float, default 0.08
        Strength of the final shrinkage applied to tiny positive entries.
    alpha : float, default 0.40
        Linear mixing weight for the diffused signal.
        0 → keep the raw √‑counts, 1 → use the fully diffused √‑counts.
    verbose : bool, default False
        If True, prints a few progress messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity / conversion to dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Library sizes (total counts per cell)
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1)                     # shape (n_cells,)
    # Guard against cells with zero library size (should be rare)
    libsize = np.where(libsize == 0, 1.0, libsize)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform (no library‑size normalisation)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 3️⃣  Build the neighbour graph on the √‑values (reversed normalisation)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_sqrt,
        n_pca=n_pca if X_sqrt.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op          # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose the data matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu          # low‑rank Nystrom representation
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the data (t steps)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Recover the full‑dimensional diffused √‑matrix
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_sqrt = graph.inverse_transform(data, columns=None)
    else:
        diffused_sqrt = data

    diffused_sqrt = scprep.utils.toarray(diffused_sqrt)

    # ------------------------------------------------------------------
    # 7️⃣  Linear blend of raw and diffused √‑values (controlled by ``alpha``)
    # ------------------------------------------------------------------
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 8️⃣  Exact library‑size restoration
    #
    #   Let s_i = Σ_j (blended_sqrt[i, j]²)  (sum of squares per cell).
    #   The scaling factor a_i = libsize_i / s_i makes
    #       Z_ij = a_i * blended_sqrt[i, j]²
    #   satisfy Σ_j Z_ij = libsize_i.
    # ------------------------------------------------------------------
    squared = blended_sqrt ** 2                       # shape (cells, genes)
    sum_sq = np.sum(squared, axis=1, keepdims=True)  # (cells, 1)

    # Avoid division by zero – cells with sum_sq == 0 receive all‑zero output
    scale = np.divide(
        libsize[:, None],
        sum_sq,
        out=np.zeros_like(sum_sq),
        where=sum_sq != 0,
    )
    denoised = squared * scale   # final denoised counts (float)

    # ------------------------------------------------------------------
    # 9️⃣  Shrinkage of tiny positive values (helps Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔚  Return a dense array with the same shape as the input.
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)  # numerical safety
    return denoised
