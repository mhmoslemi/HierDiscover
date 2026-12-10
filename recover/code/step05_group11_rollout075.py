# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (anscombe VST + averaged diffusion)
# --------------------------------------------------------------

import numpy as np
import scprep
import graphtools
from scipy import sparse
import warnings


# ------------------------------------------------------------------
# Helper – tiny‑value shrinkage
# ------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Apply x²/(x+β) to every positive entry (zeros stay zero).

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative matrix.
    beta : float
        Shrinkage strength – larger → stronger compression.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


# ------------------------------------------------------------------
# Helper – adaptive hyper‑parameters based on sparsity
# ------------------------------------------------------------------
def _adaptive_params(sparsity: float, n_cells: int, n_genes: int) -> dict:
    """
    Heuristics that work well for typical PBMC data.
    """
    # diffusion steps (t)
    if sparsity > 0.90:
        t = 4
    elif sparsity > 0.80:
        t = 3
    else:
        t = 2

    # blending weight α (0 = raw VST, 1 = fully diffused VST)
    if sparsity > 0.90:
        alpha = 0.55
    elif sparsity > 0.80:
        alpha = 0.45
    else:
        alpha = 0.35

    # shrinkage β – stronger when data are sparser
    if sparsity > 0.90:
        beta_shrink = 0.18
    elif sparsity > 0.80:
        beta_shrink = 0.13
    else:
        beta_shrink = 0.08

    # number of PCA components – at most 100, never more than genes‑1
    n_pca = min(100, max(20, n_genes // 4))

    # k‑nearest neighbours – a little larger for very big data sets
    knn = 15
    if n_cells > 15000:
        knn = 20
    if sparsity > 0.90:
        knn += 5

    # optional gene‑selection for the graph (keep most variable genes)
    # we keep at most 2000 genes to speed‑up the neighbour search.
    max_var_genes = 2000
    keep_var_genes = n_genes <= max_var_genes

    return dict(
        t=t,
        alpha=alpha,
        beta_shrink=beta_shrink,
        n_pca=n_pca,
        knn=knn,
        keep_var_genes=keep_var_genes,
        max_var_genes=max_var_genes,
    )


# ------------------------------------------------------------------
# Helper – averaged (optionally weighted) diffusion
# ------------------------------------------------------------------
def _average_diffusion(diff_op: sparse.spmatrix,
                       X: np.ndarray,
                       steps: int,
                       weight: float = 1.0) -> np.ndarray:
    """
    Compute a weighted average of the diffusion states

        (X + w·P·X + w²·P²·X + … + wᵗ·Pᵗ·X) / (1 + w + … + wᵗ)

    Parameters
    ----------
    diff_op : sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    X : np.ndarray, shape (n_cells, n_genes)
        Matrix to be diffused (already VST‑transformed).
    steps : int
        Number of diffusion steps (t).  ``steps`` ≥ 0.
    weight : float, default 1.0
        Exponential weight for later steps.  ``weight==1`` yields the simple
        arithmetic average used in the reference implementation.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Weighted average diffusion result.
    """
    if steps < 0:
        raise ValueError("steps must be non‑negative")
    if weight == 1.0:
        # simple arithmetic average – fast path
        accum = X.astype(np.float64, copy=True)
        cur = X
        for _ in range(steps):
            cur = diff_op.dot(cur)
            accum += cur
        return accum / (steps + 1)

    # weighted case
    denom = (weight ** (steps + 1) - 1) / (weight - 1)  # geometric series sum
    accum = X.astype(np.float64, copy=True)          # w⁰ = 1
    cur = X
    cur_weight = 1.0
    for _ in range(steps):
        cur = diff_op.dot(cur)
        cur_weight *= weight
        accum += cur_weight * cur
    return accum / denom


# ------------------------------------------------------------------
# Helper – Anscombe VST and its (approximate) inverse
# ------------------------------------------------------------------
def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """
    2·√(x + 3/8)  – variance stabilising transform for Poisson data.
    """
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe_transform(V: np.ndarray) -> np.ndarray:
    """
    (V/2)² – 3/8
    """
    return (V / 2.0) ** 2 - 3.0 / 8.0


# ------------------------------------------------------------------
# Main denoising function
# ------------------------------------------------------------------
def magic_denoise(
    X,
    vst: str = "anscombe",      # "anscombe" (default) or "sqrt"
    knn: int = None,
    t: int = None,
    n_pca: int = None,
    solver: str = "exact",      # kept for API compatibility, not used
    decay: float = 1.0,         # graph kernel decay (graphtools)
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = None,
    alpha: float = None,
    weight: float = 1.0,        # exponential weight for averaged diffusion
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC‑style diffusion.

    The algorithm proceeds as follows

    1. **Variance stabilising transform** – Anscombe (default) or simple √.
    2. **Neighbour graph** on the *un‑normalised* VST values.
    3. **Averaged diffusion** (`X + P·X + … + Pᵗ·X`) – optional exponential
       weighting via ``weight``.
    4. **Two‑stage tiny‑value handling** (zero‑mask + shrinkage).
    5. **Linear blend** of raw and diffused VST values (controlled by ``alpha``).
    6. **Row‑wise library‑size normalisation** (rows → sum = 1).
    7. **Exact reverse‑normalisation** for the chosen VST.
    8. **Final shrinkage**  ``x²/(x+β)``  to keep the Poisson loss low.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or scipy sparse).
    vst : {'anscombe', 'sqrt'}, default 'anscombe'
        Variance‑stabilising transform to use.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  If omitted they are
        inferred automatically from ``X`` via :func:`_adaptive_params`.
    beta_shrink : float, optional
        Strength of the final shrinkage (default = auto‑tuned).
    alpha : float, optional
        Blending weight between raw and diffused VST (default = auto‑tuned).
    weight : float, default 1.0
        Exponential weight for the averaged diffusion (≡ 1 → simple average).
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
    # 0️⃣  Convert input to dense float array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Sparsity‑driven automatic hyper‑parameter selection
    # ------------------------------------------------------------------
    sparsity = np.mean(X_arr == 0)
    if verbose:
        print("[magic_denoise] Matrix sparsity:", sparsity)

    adaptive = _adaptive_params(sparsity, n_cells, n_genes)

    if knn is None:
        knn = adaptive["knn"]
    if t is None:
        t = adaptive["t"]
    if n_pca is None:
        n_pca = adaptive["n_pca"]
    if beta_shrink is None:
        beta_shrink = adaptive["beta_shrink"]
    if alpha is None:
        alpha = adaptive["alpha"]
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print(
            "[magic_denoise] Selected params → t:",
            t,
            "α:",
            round(alpha, 3),
            "β_shrink:",
            round(beta_shrink, 3),
            "knn:",
            knn,
            "n_pca:",
            n_pca,
        )

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (no library‑size normalisation)
    # ------------------------------------------------------------------
    if vst == "anscombe":
        X_vst = _anscombe_transform(X_arr)
        # small‑value threshold must be scaled by the same factor 2
        small_thr = 2.0 * np.sqrt(beta_shrink)
    elif vst == "sqrt":
        X_vst = np.sqrt(X_arr)
        small_thr = np.sqrt(beta_shrink)
    else:
        raise ValueError("Unsupported vst – choose 'anscombe' or 'sqrt'")

    # ------------------------------------------------------------------
    # 3️⃣  (Optional) keep only the most variable genes for graph building
    # ------------------------------------------------------------------
    if adaptive["keep_var_genes"]:
        # use all genes
        X_graph = X_vst
        gene_mask = slice(None)  # identity slice
    else:
        # pick the `max_var_genes` most variable genes
        var = np.var(X_vst, axis=0)
        idx = np.argsort(var)[-adaptive["max_var_genes"] :]
        gene_mask = idx
        X_graph = X_vst[:, idx]

    # ------------------------------------------------------------------
    # 4️⃣  Build neighbour graph on the VST values
    # ------------------------------------------------------------------
    if verbose:
        print(
            "[magic_denoise] Building graph (knn=%d, n_pca=%d, knn_max=%d, genes=%d)"
            % (knn, n_pca, knn_max, X_graph.shape[1])
        )

    # graphtools automatically performs PCA (if n_pca is not None)
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 5️⃣  Averaged (optionally weighted) diffusion of the full VST matrix
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Performing averaged diffusion (t=%d, weight=%g)" % (t, weight))

    diffused_vst = _average_diffusion(diff_op, X_vst, steps=t, weight=weight)

    # ------------------------------------------------------------------
    # 6️⃣  Early pruning of extremely small diffused VST entries
    # ------------------------------------------------------------------
    if small_thr > 0:
        mask = diffused_vst < small_thr
        if np.any(mask):
            diffused_vst[mask] = 0.0

    # ------------------------------------------------------------------
    # 7️⃣  Linear blend of raw and diffused VST values (controlled by α)
    # ------------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    blended_vst = (1.0 - alpha) * X_vst + alpha * diffused_vst

    # ------------------------------------------------------------------
    # 8️⃣  Row‑wise library‑size normalisation (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=False
    )  # shape (n_cells, n_genes)

    # ------------------------------------------------------------------
    # 9️⃣  Exact reverse‑normalisation for the chosen VST
    # ------------------------------------------------------------------
    libsize = X_arr.sum(axis=1).astype(np.float64)          # L_i (vector length n_cells)

    if vst == "anscombe":
        # V = 2·√(x+3/8)  →  √(x+3/8) = V/2
        # reverse scaling:  √(x̂+3/8) = blended_norm · √L_i
        # →  x̂ = (blended_norm² · L_i)/4  – 3/8
        denoised = (np.square(blended_norm) * libsize[:, None]) / 4.0 - 3.0 / 8.0
    else:  # sqrt
        denoised = np.square(blended_norm) * libsize[:, None]

    # ------------------------------------------------------------------
    # 🔟  Clip any rounding‑induced negatives
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Final shrinkage of very small positive entries
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] Applying final shrinkage (β = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🎉  Return dense denoised matrix
    # ------------------------------------------------------------------
    return denoised
