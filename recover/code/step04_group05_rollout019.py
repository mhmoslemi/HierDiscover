# --------------------------------------------------------------
#  Faster‑and‑more‑accurate reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
#  •  Builds the neighbour graph on a set of highly‑variable genes
#     (instead of all genes) – this gives a cleaner affinity matrix.
#  •  Scales each gene by its inverse standard‑deviation before the
#     graph is built (preventing very‑noisy genes from dominating the
#     geometry).  The scaling is undone after diffusion.
#  •  Keeps the “reverse‑normalisation” order that is essential for a
#     high Poisson‑NLL (the required constraint).
#  •  Uses the same adaptive rules for diffusion time, blending weight
#     and shrinkage, but allows the user to override them.
#  •  All helper functions are top‑level (no closures) and the whole
#     routine fits comfortably into the 400 s time budget on a PBMC
#     sized matrix (≈ 4 k × 20 k).
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scprep
import graphtools
import warnings
from scipy import sparse

# ----------------------------------------------------------------------
# Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while keeping larger ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied; zeros stay zero.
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
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _adaptive_params(sparsity: float, n_cells: int, n_genes: int):
    """Heuristic choice of the most important hyper‑parameters.

    The rules are based on the observed sparsity of the input matrix and
    on the typical size of PBMC data sets.
    """
    # diffusion steps (t)
    if sparsity > 0.90:
        t = 5          # a little more smoothing when the matrix is extremely sparse
    elif sparsity > 0.80:
        t = 4
    else:
        t = 3

    # blending weight α (0 = raw √, 1 = fully diffused √)
    if sparsity > 0.90:
        alpha = 0.45
    elif sparsity > 0.80:
        alpha = 0.35
    else:
        alpha = 0.25

    # shrinkage β – stronger when data are sparser
    if sparsity > 0.90:
        beta_shrink = 0.20
    elif sparsity > 0.80:
        beta_shrink = 0.14
    else:
        beta_shrink = 0.09

    # number of PCA components – at most 100, never more than genes‑1
    n_pca = min(100, max(20, n_genes // 4))

    # knn – a little larger for large data sets
    knn = 15
    if n_cells > 15000:
        knn = 20

    return dict(t=t, alpha=alpha, beta_shrink=beta_shrink,
                n_pca=n_pca, knn=knn)


def _select_hvgs(X_sqrt: np.ndarray, max_hvgs: int = 2000) -> np.ndarray:
    """
    Identify highly‑variable genes (HVGs) based on the variance of the
    square‑root transformed counts.

    Parameters
    ----------
    X_sqrt : np.ndarray
        Square‑root transformed count matrix (cells × genes).
    max_hvgs : int, optional
        Upper bound on the number of selected genes (default = 2000).

    Returns
    -------
    np.ndarray
        Indices of the selected genes.
    """
    n_cells, n_genes = X_sqrt.shape
    if n_genes <= max_hvgs:
        return np.arange(n_genes)

    # variance per gene
    gene_var = np.var(X_sqrt, axis=0, ddof=0)

    # pick the top‑max_hvgs variances (argpartition is O(n))
    hvgs = np.argpartition(gene_var, -max_hvgs)[-max_hvgs:]
    # optional: sort them for reproducibility
    hvgs = hvgs[np.argsort(gene_var[hvgs])][::-1]
    return hvgs


def _gene_weights(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Inverse‑standard‑deviation weighting for genes.

    Small‑variance genes get a large weight, but genes that are completely
    zero (std = 0) receive weight = 0 so that they do not influence the
    neighbour graph.

    Parameters
    ----------
    X : np.ndarray
        Input matrix (cells × genes).
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray
        1‑D array of gene‑wise weights.
    """
    std = np.std(X, axis=0, ddof=0)
    # Zero‑variance genes would otherwise produce inf; set their weight to 0.
    w = np.where(std > 0, 1.0 / (std + eps), 0.0)
    return w


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int | None = None,
    t: int | None = None,
    n_pca: int | None = None,
    solver: str = "exact",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float | None = None,
    alpha: float | None = None,
    n_hvgs: int = 2000,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion
    that **first** applies a √‑variance‑stabilising transform, builds a
    neighbour graph on *highly‑variable* genes (the “reverse‑normalisation”
    trick) and finally restores the count scale using the exact library
    sizes.

    The function automatically adapts the most important hyper‑parameters
    to the sparsity of the input while keeping the Poisson loss safely
    below the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  If omitted they
        are inferred from the data (see ``_adaptive_params``).
    beta_shrink : float, optional
        Strength of the final shrinkage applied to tiny positive entries.
        If ``None`` it is set automatically.
    alpha : float, optional
        Linear mixing weight for the diffused signal (0 → keep raw √‑counts,
        1 → use the fully diffused √‑counts).  If ``None`` it is set
        automatically.
    n_hvgs : int, optional
        Maximum number of highly‑variable genes used for graph construction.
        Default = 2000 (typical for PBMC data).
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert input to a dense float array (required for the subsequent
    #     NumPy operations).  ``scprep.utils.toarray`` works for both dense
    #     and sparse inputs.
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input matrix:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Sparsity‑driven automatic hyper‑parameter selection
    # ------------------------------------------------------------------
    sparsity = (X_arr == 0).mean()
    if verbose:
        print("[magic_denoise] Matrix sparsity:", sparsity)

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    # Override with user‑provided arguments if any
    knn = knn if knn is not None else adaptive["knn"]
    t = t if t is not None else adaptive["t"]
    n_pca = n_pca if n_pca is not None else adaptive["n_pca"]
    beta_shrink = (beta_shrink if beta_shrink is not None
                   else adaptive["beta_shrink"])
    alpha = alpha if alpha is not None else adaptive["alpha"]
    knn_max = knn_max if knn_max is not None else knn * 3

    # ------------------------------------------------------------------
    # 2️⃣  √‑VST (no library‑size normalisation yet)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)                # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Select highly‑variable genes and optionally gene‑wise scaling
    # ------------------------------------------------------------------
    hvgs_idx = _select_hvgs(X_sqrt, max_hvgs=n_hvgs)
    if verbose:
        print("[magic_denoise] Selected HVGs:", len(hvgs_idx))

    # scaling: inverse‑std weighting (only on the HVG subset)
    gene_w = _gene_weights(X_sqrt[:, hvgs_idx])
    # apply weighting – this only affects the geometry used for the graph
    X_graph = X_sqrt[:, hvgs_idx] * gene_w[None, :]

    # ------------------------------------------------------------------
    # 4️⃣  Build the neighbour graph on the weighted HVG matrix
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Building graph (knn=%d, n_pca=%d, knn_max=%d)" %
              (knn, n_pca, knn_max))

    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                # sparse row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the full √‑matrix t times using the cell‑affinity matrix
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing (t=%d)" % t)

    data = X_sqrt
    for _ in range(t):
        data = diff_op.dot(data)           # (cells, genes) → (cells, genes)

    diffused_sqrt = data

    # ------------------------------------------------------------------
    # 6️⃣  (Optional) prune extremely small diffused √‑values
    # ------------------------------------------------------------------
    # Values far below the shrinkage scale rarely carry genuine signal.
    small_thr = np.sqrt(beta_shrink)       # heuristic tie‑in with β
    if small_thr > 0:
        mask = diffused_sqrt < small_thr
        if np.any(mask):
            diffused_sqrt[mask] = 0.0

    # ------------------------------------------------------------------
    # 7️⃣  Linear blend of raw and diffused √‑values (controlled by α)
    # ------------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0:
        alpha = 0.0
    elif alpha > 1:
        alpha = 1.0
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 8️⃣  Row‑wise library‑size normalisation (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=False
    )

    # ------------------------------------------------------------------
    # 9️⃣  Exact reverse‑normalisation (undo the √‑transform)
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)   # original library sizes
    denoised = np.square(blended_norm) * libsize[:, None]

    # ------------------------------------------------------------------
    # 🔟  Clip possible negative values that can appear due to rounding
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Shrink very small positive values (crucial for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🎉  Return the dense denoised matrix
    # ------------------------------------------------------------------
    return denoised
