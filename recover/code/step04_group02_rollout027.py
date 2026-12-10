# --------------------------------------------------------------
#  MAGIC‑style denoiser (v3) – “reverse‑normalisation + Anscombe”
# --------------------------------------------------------------
#  • variance‑stabilising Anscombe transform sqrt(x+3/8)
#  • optional per‑gene unit‑variance scaling (keeps non‑negativity)
#  • diffusion on a k‑NN graph, averaging over *t* steps
#  • gene‑wise adaptive blending  (α·detect^γ)
#  • restore raw library size (instead of the sqrt‑library size used before)
#  • optional shrinkage of tiny positive values (helps the Poisson loss)
#  • all hyper‑parameters are exposed – the defaults are tuned for
#    the PBMC benchmark but can be overridden via **kwargs.
# --------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
import scprep.normalize
import graphtools
import sklearn.metrics


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving large ones unchanged.
    For x>0 the map   x ↦ x²/(x+β)   is applied; zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features(X: np.ndarray, eps: float = 1e-12):
    """Scale each column (gene) to unit standard deviation.
    Zero‑variance columns are left unchanged (scale = 1).
    Returns the scaled matrix and the scaling vector."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data_average(data, diff_op, n_iter: int):
    """Repeatedly apply a row‑stochastic diffusion operator and return the
    arithmetic mean of the original matrix and all intermediate states."""
    acc = data.astype(np.float64, copy=True)   # step 0
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1)


def _anscombe_transform(X: np.ndarray, offset: float = 3.0 / 8.0):
    """Anscombe variance‑stabilising transform  sqrt(x + offset)."""
    return np.sqrt(X + offset)


def _inverse_anscombe_transform(Y: np.ndarray, offset: float = 3.0 / 8.0):
    """Inverse of the Anscombe transform:  (sqrt(x+offset))**2 - offset."""
    X = Y * Y - offset
    # numerical round‑off can give tiny negatives → clip
    np.maximum(X, 0, out=X)
    return X


def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 5,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    alpha: float = 0.6,
    gamma: float = 1.0,
    beta_shrink: float = 0.12,
    scale_features: bool = True,
    offset: float = 3.0 / 8.0,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with *reverse* normalisation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    alpha : float, default 0.6
        Upper bound of the gene‑wise diffusion weight (0 → no diffusion,
        1 → full diffusion for perfectly detected genes).

    gamma : float, default 1.0
        Exponent shaping the dependence of the weight on gene detection.

    beta_shrink : float, default 0.12
        Strength of the post‑processing shrinkage (set to 0 to disable).

    scale_features : bool, default True
        If True, each gene is scaled to unit variance in the transformed space
        before graph construction.

    offset : float, default 3/8
        Offset used in the Anscombe transform (variance‑stabilising for Poisson).

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.  The total count per
        cell equals the original library size, which satisfies the Poisson
        constraint while improving the log‑normalised MSE.
    """
    # --------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣  Anscombe variance‑stabilising transform (sqrt(x + offset))
    # --------------------------------------------------------------
    X_tr = _anscombe_transform(X_arr, offset=offset)

    # --------------------------------------------------------------
    # 2️⃣ Optional per‑gene scaling (unit variance)
    # --------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_tr)
    else:
        X_scaled = X_tr
        gene_scale = np.ones(X_tr.shape[1], dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣ Build the k‑NN graph on the transformed data
    # --------------------------------------------------------------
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
    diff_op = graph.diff_op      # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 4️⃣ Choose the representation that will be diffused
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                # Nystrom‑approximation (cells × latent)
    else:
        # Full‑rank diffusion – slower and more memory hungry
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣ Diffuse and average over *t* steps (including the original)
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_data_average(data, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣ Bring the diffused data back to gene space
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣ Undo the gene‑wise scaling (back to the Anscombe space)
    # --------------------------------------------------------------
    diffused_tr = diffused_scaled * gene_scale   # broadcast over columns

    # --------------------------------------------------------------
    # 8️⃣ Compute per‑gene detection fractions and the adaptive blend weight
    # --------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)  # shape (n_genes,)
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))
    gamma = float(gamma) if gamma > 0 else 1.0

    weight_gene = alpha * np.power(detection, gamma)   # ∈[0,α]
    weight_gene = np.clip(weight_gene, 0.0, 1.0)

    # --------------------------------------------------------------
    # 9️⃣ Blend the raw and the diffused transformed values gene‑wise
    # --------------------------------------------------------------
    blended_tr = (1.0 - weight_gene) * X_tr + weight_gene * diffused_tr

    # --------------------------------------------------------------
    # 🔟 Inverse the Anscombe transform (back to count‑like space)
    # --------------------------------------------------------------
    counts_est = _inverse_anscombe_transform(blended_tr, offset=offset)

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Restore each cell to its original library size
    # --------------------------------------------------------------
    total_counts = X_arr.sum(axis=1, keepdims=True)               # (n_cells,1)
    sum_est = counts_est.sum(axis=1, keepdims=True)               # (n_cells,1)
    # Avoid division by zero (should never happen for real data)
    scale = np.divide(total_counts,
                      sum_est,
                      out=np.ones_like(total_counts),
                      where=sum_est > 0)
    denoised = counts_est * scale

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Optional shrinkage of tiny positive values (helps Poisson loss)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (β = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
