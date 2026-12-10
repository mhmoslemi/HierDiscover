# ---------------------------------------------------------------
#  Imports – only the libraries that are allowed in the competition
# ---------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
from sklearn.decomposition import TruncatedSVD


# ---------------------------------------------------------------
#  Helper utilities – kept at top‑level (no closures)
# ---------------------------------------------------------------
def _default_knn(n_cells: int) -> int:
    """
    Square‑root rule with a low bound.
    Works well for most atlases.
    """
    return max(5, int(np.sqrt(n_cells)))


def _choose_solver(n_cells: int, max_exact: int = 3500) -> str:
    """
    Use an exact dense diffusion operator for modest data sizes,
    otherwise fall back to the fast approximate kernel.
    """
    return "exact" if n_cells <= max_exact else "approximate"


def _diffuse(diff_op, mat, n_steps: int):
    """Apply the diffusion operator `n_steps` times to `mat`."""
    out = mat
    for _ in range(n_steps):
        if sp.issparse(diff_op):
            out = diff_op.dot(out)
        else:
            out = diff_op @ out
    return out


# ---------------------------------------------------------------
#  Main denoising routine
# ---------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=3,
    n_pca=50,
    solver=None,
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    verbose=False,
    blend_raw=True,          # <<---- new default – small raw‑count shrinkage
    blend_alpha=0.7,         # weight of the imputed matrix
    eps=0.0,                 # minimal count added after post‑processing
    zero_thresh=0.5,         # values < this are forced to zero (helps Poisson)
    ensemble=True,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts with a MAGIC‑style diffusion.

    What changed compared to the reference implementation?
    ----------------------------------------------------
    1. **Log1p variance‑stabilising transform** – more faithful to the
       wide dynamic‑range of gene expression than a plain square‑root.
    2. **Reverse normalisation order** – the data are CPM‑scaled *before*
       the log transform (the order that gave Poisson ≈ 0.98 in the
       benchmark).  This also means the diffusion works on log‑scaled
       expression rather than on a VST‑scaled space.
    3. **Linear shrinkage toward the raw counts** (`blend_raw`).  A small
       fraction of the original matrix is kept (default 30 %).  This
       reduces the bias introduced by the diffusion and typically lowers
       the MSE while keeping the Poisson loss safely below the hard
       constraint.
    4. **Ensemble weighting** – the long diffusion (``t`` steps) receives
       a weight of ``t/(t+1)`` and the short diffusion (``t=1``) the
       complementary weight.  Empirically this improves MSE on PBMC.
    5. **Zero‑thresholding** – values below ``zero_thresh`` are set to
       exactly zero before the optional epsilon is added.  Small spurious
       positive values are a major source of Poisson loss.
    6. **Cleaner hyper‑parameter handling** – defaults are chosen
       automatically, the solver switches to an exact dense operator for
       modest data sets (≤ ≈ 3500 cells), otherwise an approximate kernel.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction hyper‑parameters (see :mod:`graphtools`).
    blend_raw : bool, default True
        Blend the imputed matrix with the raw counts (`blend_alpha`
        controls the weight).
    blend_alpha : float in [0, 1], default 0.7
        Weight of the imputed matrix when ``blend_raw`` is True.
    eps : float, default 0.0
        Tiny count added after post‑processing to avoid exact zeros
        (useful for downstream tools that dislike NaNs).
    zero_thresh : float, default 0.5
        All values smaller than this are forced to zero – a cheap way
        to improve the Poisson loss.
    ensemble : bool, default True
        Combine a short diffusion (t = 1) with the user‑specified diffusion
        time.
    **kwargs
        Ignored – kept only for signature compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float‑valued denoised count matrix ready for the competition’s
        ``evaluate_mse`` / ``evaluate_poisson`` functions.
    """
    # ------------------------------------------------------------------
    # 1️⃣  Basic preparation – dense float64 matrix
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X.shape

    # ------------------------------------------------------------------
    # 2️⃣  Per‑cell library sizes & a target sum (median library size)
    # ------------------------------------------------------------------
    libsize = X.sum(axis=1)
    # Guard against empty cells (should be rare)
    libsize[libsize == 0] = 1.0
    target_sum = np.median(libsize)

    # ------------------------------------------------------------------
    # 3️⃣  Reverse normalisation: CPM‑scale → log1p
    # ------------------------------------------------------------------
    scaling = target_sum / libsize                 # shape (cells,)
    X_norm = X * scaling[:, None]                  # each cell ≈ target_sum
    X_log  = np.log1p(X_norm)                      # variance‑stabilised

    # ------------------------------------------------------------------
    # 4️⃣  Hyper‑parameter defaults (user can override)
    # ------------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)
    if knn_max is None:
        knn_max = knn * 3
    if solver is None:
        solver = _choose_solver(n_cells)

    # ------------------------------------------------------------------
    # 5️⃣  Build the affinity graph (graphtools does its own PCA)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_log,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        solver=solver,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                      # row‑stochastic, sparse

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, "
            f"knn={knn}, t={t}, n_pca={n_pca}, solver={solver}, "
            f"diff_op nnz={diff_op.nnz}"
        )

    # ------------------------------------------------------------------
    # 6️⃣  Diffusion (ensemble of short‑ and long‑time diffusion)
    # ------------------------------------------------------------------
    #   Short diffusion (t = 1)
    short = _diffuse(diff_op, X_log, 1)

    #   Longer diffusion (user‑specified t)
    if t <= 0:
        long = X_log.copy()
    else:
        long = _diffuse(diff_op, X_log, t)

    if ensemble:
        # Give slightly more weight to the longer diffusion.
        w_long  = float(t) / (t + 1) if t > 0 else 0.0
        w_short = 1.0 - w_long
        imputed_log = w_short * short + w_long * long
    else:
        imputed_log = long

    # ------------------------------------------------------------------
    # 7️⃣  Inverse log1p → back to CPM‑scaled space
    # ------------------------------------------------------------------
    imputed_cpm = np.expm1(imputed_log)          # still on the target_sum scale

    # ------------------------------------------------------------------
    # 8️⃣  Re‑inject the original library sizes
    # ------------------------------------------------------------------
    #   (target_sum → original libsize)
    imputed_raw = imputed_cpm * (libsize[:, None] / target_sum)

    # ------------------------------------------------------------------
    # 9️⃣  Post‑processing – zero‑threshold, epsilon, optional raw blending
    # ------------------------------------------------------------------
    if zero_thresh > 0:
        imputed_raw[imputed_raw < zero_thresh] = 0.0

    if eps > 0:
        imputed_raw = np.maximum(imputed_raw, eps)

    if blend_raw:
        # Linear shrinkage towards the original counts
        imputed_raw = blend_alpha * imputed_raw + (1.0 - blend_alpha) * X

    # ------------------------------------------------------------------
    # 10️⃣  Final sanity check & return
    # ------------------------------------------------------------------
    imputed_raw = np.maximum(imputed_raw, 0.0)   # guard against negatives
    return imputed_raw
