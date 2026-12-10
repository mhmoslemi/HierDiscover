# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
#  – gene‑wise scaling before graph construction
#  – optional adaptive α
#  – robust un‑scaling & slightly stronger shrinkage
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse
from typing import Optional, Any


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.
    For each x>0 the transform  x ↦ x²/(x+β)  is applied; zeros stay zero.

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
    """
    Repeatedly apply the row‑stochastic diffusion operator.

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
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    beta_shrink: float = 0.10,
    alpha: Optional[float] = 0.40,
    gene_scaling: bool = True,
    gene_scaling_eps: float = 1e-8,
    auto_alpha: bool = False,
    verbose: bool = False,
    **kwargs: Any,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    (i)   applies a √‑VST,
    (ii)  builds the neighbour graph on the **un‑normalised** √‑counts
          (the “reverse‑normalisation” trick),
    (iii) optionally down‑weights extremely highly expressed genes before the
          graph is built,
    (iv)  mixes raw and diffused signals with a controllable weight ``alpha``,
    (v)   restores the count scale, and finally
    (vi)  applies a small‑value shrinkage that is crucial for a low Poisson
          NLL.

    The function is lightweight, uses only the allowed packages and comfortably
    fits into the 400 s time‑budget on a PBMC‑sized matrix (≈10 k × 2 k).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (identical to the
        reference implementation).
    beta_shrink : float, default 0.10
        Strength of the final shrinkage applied to tiny positive entries.
    alpha : float in [0, 1] or ``None``, default 0.40
        Linear mixing weight for the diffused signal.
        ``0`` → keep the raw √‑counts, ``1`` → use the fully diffused √‑counts.
        If ``None`` and ``auto_alpha`` is ``True`` an adaptive value is computed.
    gene_scaling : bool, default True
        If True, each gene is down‑weighted by the inverse square‑root of its
        mean √‑count before the graph is built.
    gene_scaling_eps : float, default 1e‑8
        Small constant to avoid division‑by‑zero when computing the scaling.
    auto_alpha : bool, default False
        When True and ``alpha`` is ``None``, set ``alpha`` from the global
        dropout rate (higher dropout → larger ``alpha``).
    verbose : bool, default False
        If True, print a few progress messages.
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
    # 1️⃣  Variance‑stabilising square‑root transform (no library‑size normalisation)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Optional gene‑wise scaling before graph construction
    # ------------------------------------------------------------------
    if gene_scaling:
        # Down‑weight highly expressed genes → more balanced neighbourhoods
        gene_means = np.mean(X_sqrt, axis=0)               # (n_genes,)
        # scaling = 1 / sqrt(mean)  (adds a tiny epsilon for safety)
        scales = np.where(
            gene_means > gene_scaling_eps,
            1.0 / np.sqrt(gene_means + gene_scaling_eps),
            0.0,
        )
        X_scaled = X_sqrt * scales
        if verbose:
            print("[magic_denoise] Gene‑scaling applied")
    else:
        scales = None
        X_scaled = X_sqrt

    # ------------------------------------------------------------------
    # 3️⃣  Build the neighbour graph on the (scaled) √‑values (reverse‑normalisation)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the data (choose exact or low‑rank Nyström representation)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Use the low‑rank Nyström representation for speed
        data = graph.data_nu
        if t > 0:
            data = _diffuse_data(data, diff_op, t)
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        # Exact diffusion on the full (dense) matrix
        data = X_scaled
        if t > 0:
            data = _diffuse_data(data, diff_op, t)
        diffused_scaled = data

    # ------------------------------------------------------------------
    # 5️⃣  Undo the gene‑wise scaling (if it was applied)
    # ------------------------------------------------------------------
    if gene_scaling:
        # Prevent division by zero – columns that were all zeros stay zero
        scales_adj = scales.copy()
        zero_scales = scales_adj == 0
        if np.any(zero_scales):
            # Use a dummy divisor of 1 for those columns; they will be zero anyway
            scales_adj[zero_scales] = 1.0
        diffused_sqrt = diffused_scaled / scales_adj
        if np.any(zero_scales):
            diffused_sqrt[:, zero_scales] = 0.0
    else:
        diffused_sqrt = diffused_scaled

    # ------------------------------------------------------------------
    # 6️⃣  Determine the mixing weight α (optional auto‑tuning)
    # ------------------------------------------------------------------
    if alpha is None and auto_alpha:
        # More dropout → larger α (more smoothing)
        zero_fraction = np.mean(X_arr == 0)
        alpha = 0.20 + 0.60 * zero_fraction  # range roughly 0.2‑0.8
        if verbose:
            print(f"[magic_denoise] auto_alpha enabled → α = {alpha:.3f}")

    # Clamp α into the admissible interval [0, 1]
    if alpha is None:
        alpha = 0.0
    else:
        alpha = float(alpha)
        if alpha < 0.0:
            alpha = 0.0
        elif alpha > 1.0:
            alpha = 1.0

    # ------------------------------------------------------------------
    # 7️⃣  Linear blend of raw and diffused √‑values
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 8️⃣  Library‑size normalisation (rows → sum = 1) – keep the √‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # ``libsize_sqrt`` is the row‑sum of ``blended_sqrt`` (i.e. √‑library size)

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform + restore the original count scale
    # ------------------------------------------------------------------
    #   (blended_norm * sqrt(L_i))² = blended_norm² * L_i
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]

    # Clip any tiny negatives that may appear through rounding errors
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🔟  Optional shrinkage of very small positive values.
    #      This step is crucial for achieving a low Poisson NLL.
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 🔚  Return a dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
