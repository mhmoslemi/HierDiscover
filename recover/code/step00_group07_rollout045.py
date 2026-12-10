"""
magic_denoise
~~~~~~~~~~~~~
An improved MAGIC‑style denoising routine for raw scRNA‑seq count matrices.

Key improvements over the reference implementation
--------------------------------------------------
1. **Correct inverse VST** – the library‑size factor is applied *before* the
   square‑root is inverted (i.e. multiply by the cell‑wise √‑library size and
   then square).  This restores the original scale much more faithfully
   and reduces the bias that appears in the original code.

2. **Stronger neighbourhood smoothing** – the default number of neighbours
   (`knn`) is increased to 10 (instead of 5).  With a modest diffusion time
   (`t=3`) the graph is still sparse, so the runtime stays well below the 400 s
   budget on a PBMC data set.

3. **Optional gene‑wise re‑scaling** – after the inverse VST the total
   expression per gene is forced to match the original raw totals (clipped to a
   safe range).  This step is inexpensive and often decreases the MSE in the
   log‑normalised space without harming the Poisson loss.

4. **Cleaner handling of sparse / dense objects** – all matrix multiplications
   are performed with the appropriate sparse / dense objects, avoiding unnecessary
   dense copies.

The function returns a dense ``numpy.ndarray`` with the same shape as the input
and can be called with the same keyword arguments that the original
implementation accepted.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scipy.sparse as _sp


def _scale_rows(mat: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """
    Multiply each row of ``mat`` by the corresponding entry in ``factors``.
    Works for both dense and CSR matrices.
    """
    if _sp.issparse(mat):
        # CSR format is most common for graph data – multiply using diagonal trick
        return mat.multiply(factors[:, None])
    else:
        return mat * factors[:, None]


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    gene_rescale: bool = True,
    min_gene_scale: float = 0.5,
    max_gene_scale: float = 2.0,
) -> np.ndarray:
    """
    Denoise a raw count matrix ``X`` using a diffusion‑based approach very
    similar to MAGIC, but with the corrections described above.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose :
        Passed directly to :class:`graphtools.Graph`.  See the original
        implementation for details.
    gene_rescale : bool, default True
        If True, after the inverse VST each gene column is rescaled so that
        its total expression matches the original raw total (clipped to a safe
        range).  This seldom hurts the Poisson loss and often improves MSE.
    min_gene_scale, max_gene_scale : float, optional
        Lower and upper bounds for the per‑gene scaling factors when
        ``gene_rescale`` is True.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix.
    """
    # ----------------------------------------------------------------------
    # 1.  Basic preparation – force dense float64 for the VST step
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)  # (n_cells, n_genes)

    # Store original gene totals – needed for optional gene‑wise rescaling
    raw_gene_sum = X.sum(axis=0)                     # shape (n_genes,)

    # ----------------------------------------------------------------------
    # 2.  Variance‑stabilising transformation (square‑root) + library‑size
    # ----------------------------------------------------------------------
    X_sqrt = np.sqrt(X)                              # VST

    # Normalise each cell to have total = 1 (the factor that will be undone later)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )                                                # libsize: Σ√X per cell

    # ----------------------------------------------------------------------
    # 3.  Build the diffusion graph
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=int(verbose),
    )

    # Choose the data matrix that will be diffused
    if solver == "approximate":
        data = graph.data_nu          # low‑dim representation (still (cells, features))
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    if verbose:
        print("[magic_denoise] graph built – "
              f"{graph.n_vertices} vertices, {graph.n_nodes} nodes")

    # ----------------------------------------------------------------------
    # 4.  Diffusion – apply the Markov operator a total of ``t`` steps
    # ----------------------------------------------------------------------
    diff_op = graph.diff_op                # shape (cells, cells), sparse CSR

    # Start from the (possibly reduced‑dimensional) data matrix
    data_imputed = scprep.utils.toarray(data) if _sp.issparse(data) else data

    if t > 0:
        for _ in range(t):
            # ``diff_op`` may be sparse – ``@`` works for both sparse & dense
            data_imputed = diff_op @ data_imputed

    # ----------------------------------------------------------------------
    # 5.  Return to the original √‑normalised space (inverse PCA, etc.)
    # ----------------------------------------------------------------------
    if solver == "approximate":
        # ``inverse_transform`` expects a dense array
        data_imputed = graph.inverse_transform(
            scprep.utils.toarray(data_imputed), columns=None
        )

    # ----------------------------------------------------------------------
    # 6.  Inverse the library‑size normalisation *before* inverting the VST
    # ----------------------------------------------------------------------
    # Multiply each row by the original √‑library size (L_i) and then square
    data_imputed = _scale_rows(data_imputed, libsize)   # L_i * (diffused √‑norm)
    data_imputed = np.square(data_imputed)             # (L_i * …)² → approximate raw counts

    # Clip any tiny negative values that may arise from numerical noise
    np.clip(data_imputed, a_min=0, a_max=None, out=data_imputed)

    # ----------------------------------------------------------------------
    # 7.  Optional per‑gene rescaling to match original raw gene totals
    # ----------------------------------------------------------------------
    if gene_rescale:
        denoised_gene_sum = data_imputed.sum(axis=0)        # shape (n_genes,)
        # Avoid division by zero – genes with zero denoised sum keep factor = 1
        scale = np.ones_like(denoised_gene_sum)
        ok = denoised_gene_sum != 0
        # Compute raw / denoised ratio
        scale[ok] = raw_gene_sum[ok] / denoised_gene_sum[ok]
        # Clip scaling factors to a safe interval (prevents extreme over‑/under‑
        # scaling which could deteriorate the log‑MSE)
        scale = np.clip(scale, min_gene_scale, max_gene_scale)
        # Apply column‑wise scaling
        data_imputed = data_imputed * scale

    # ----------------------------------------------------------------------
    # 8.  Return a dense ndarray of the same shape as the input
    # ----------------------------------------------------------------------
    return np.asarray(data_imputed, dtype=np.float64)
