# --------------------------------------------------------------
#  MAGIC‑v2 – PBMC‑tuned with gene‑wise scaling and stronger
#  smoothing.  The algorithm follows the “reverse‑normalisation”
#  recipe but first standardises the √‑transformed matrix so that
#  the neighbour graph is built on a variance‑stabilised, unit‑
#  variance representation.  The diffusion step is a little
#  deeper (t=4) and the raw/diffused blend is shifted towards the
#  diffused component (α≈0.5).  Finally a mild shrinkage of tiny
#  positive entries keeps the Poisson NLL below the hard‑constraint.
#
#  The implementation stays completely within the permitted
#  libraries, uses only in‑memory operations and finishes well
#  under the 400 s budget for a typical 10 k × 2 k PBMC matrix.
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scprep
import graphtools
from scipy import sparse


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries.

    For each x > 0 the transformation  x ↦ x² / (x + β)  is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller – crucial for a low
    Poisson NLL.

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
    """Repeatedly apply a row‑stochastic diffusion operator.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused matrix (dense).
    """
    # ``diff_op`` is sparse; ``dot`` works with a dense ``data``.
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    knn: int = 20,
    t: int = 4,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    beta_shrink: float = 0.06,
    alpha: float = 0.50,
    verbose: bool = False,
    metric: str = "euclidean",
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an improved
    MAGIC‑style diffusion:

    * √‑VST (variance‑stabilising transform) on the raw counts.
    * Gene‑wise unit‑variance scaling before graph construction.
    * Diffusion on the scaled √‑matrix (deeper diffusion, more
      neighbours).
    * Linear blending of raw and diffused √‑values.
    * Inverse √‑transform → denoised (fractional) counts.
    * Optional shrinkage of tiny positives to meet the Poisson‑NLL
      constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.

    beta_shrink : float, default 0.06
        Strength of the final shrinkage applied to tiny positive
        entries (larger → more aggressive compression).

    alpha : float, default 0.50
        Linear mixing weight for the diffused signal.
        0 → keep the raw √‑counts, 1 → use the fully diffused √‑counts.

    metric : str, default ``"euclidean"``
        Distance metric for the neighbour graph (``"cosine"`` can also be
        used).  It is passed straight to :class:`graphtools.Graph`.

    verbose : bool, default False
        If True, emit a few progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative
        and can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to a dense float array (keep a copy for safety)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input matrix shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  √‑VST (variance‑stabilising transform)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Gene‑wise scaling (unit variance) – improves the Euclidean
    #     geometry on which the k‑NN graph is built.
    # ------------------------------------------------------------------
    gene_var = np.var(X_sqrt, axis=0, ddof=1) + 1e-8          # avoid div‑by‑0
    gene_sd = np.sqrt(gene_var)
    # Prevent division by zero for completely invariant genes
    gene_sd[gene_sd == 0] = 1.0
    X_scaled = X_sqrt / gene_sd

    # ------------------------------------------------------------------
    # 3️⃣  Build the neighbour graph on the scaled √‑values
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Note: the Graph class internally performs an optional PCA on the
    # supplied matrix (here we already supply the scaled matrix).
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        metric=metric,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op                     # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose the data matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank Nystrom representation (fast for >5 k cells)
        data = graph.data_nu
    else:
        # Exact diffusion on the full (dense) matrix
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse ``t`` times (power of the diffusion operator)
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Project back to the original (scaled) feature space
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    # ``diffused_scaled`` may contain tiny negative values because of
    # numerical round‑off – clip them.
    np.maximum(diffused_scaled, 0, out=diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣  Linear blend of raw and diffused √‑values (in the *scaled* space)
    # ------------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0:
        alpha = 0.0
    elif alpha > 1:
        alpha = 1.0

    blended_scaled = (1.0 - alpha) * X_scaled + alpha * diffused_scaled

    # ------------------------------------------------------------------
    # 8️⃣  Undo the gene‑wise scaling → back to the √‑domain
    # ------------------------------------------------------------------
    blended_sqrt = blended_scaled * gene_sd

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform → (fractional) counts
    # ------------------------------------------------------------------
    denoised = np.square(blended_sqrt)

    # Clip any possible negative artefacts (should be none after the
    # square) for robustness.
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🔟  Optional shrinkage of very small positive values.
    #     This step is essential for obtaining a Poisson NLL below the
    #     hard constraint while having minimal impact on the MSE.
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Compressing tiny values with β={beta_shrink}")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 📦  Return a dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
