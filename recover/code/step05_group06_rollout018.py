# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC‑style denoiser (v4)
# --------------------------------------------------------------
# Imports – allowed libraries only
import numpy as np
import scprep
import scprep.normalize
import graphtools
from scipy import sparse
import sklearn.metrics

# ------------------------------------------------------------------
# Helper functions (all top‑level, no closures)
# ------------------------------------------------------------------

def _shrink_small_values_per_gene(X: np.ndarray, beta_vec: np.ndarray) -> np.ndarray:
    """
    Gene‑wise shrinkage of tiny positive entries using the transformation
    x ↦ x² / (x + β_i).  For x = 0 the output stays 0.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative matrix (typically the denoised counts).
    beta_vec : np.ndarray, shape (n_genes,)
        Positive shrinkage strength for each gene.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    beta = np.asarray(beta_vec, dtype=np.float64, copy=False)

    # Broadcast β across rows – safe because β > 0 for every gene
    # The formula automatically returns 0 for X == 0.
    return (X * X) / (X + beta)


def _shrink_small_values_global(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Legacy global version – kept for backward compatibility.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse_data_average(data, diff_op, n_iter):
    """
    Apply the diffusion operator `diff_op` repeatedly `n_iter` times and
    return the *average* of all intermediate states (including the original).

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Averaged diffused matrix (dense).
    """
    acc = data.astype(np.float64, copy=True)
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1)


def _robust_scale_features(X: np.ndarray, eps: float = 1e-12):
    """
    Scale each gene by a robust dispersion estimate (MAD).  Genes whose
    MAD is extremely small fall back to the standard deviation; completely
    constant genes are left unchanged (scale = 1).

    Returns the scaled matrix and the per‑gene scaling factors.
    """
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)

    # Replace near‑zero MAD with σ
    scale = mad.copy()
    low = scale < eps
    if np.any(low):
        std = np.std(X[:, low], axis=0)
        scale[low] = np.where(std > eps, std, 1.0)

    # Guard against division by zero
    scale[scale < eps] = 1.0
    X_scaled = X / scale
    return X_scaled, scale


def _sigmoid_gene_weight(detection: np.ndarray,
                         alpha: float = 0.7,
                         k: float = 20.0,
                         midpoint: float = 0.07) -> np.ndarray:
    """
    Sigmoid‑shaped diffusion weight per gene from its detection fraction.

    weight = α / (1 + exp(-k·(detection − midpoint)))

    Parameters
    ----------
    detection : np.ndarray, shape (n_genes,)
        Fraction of cells with a non‑zero count for each gene.
    alpha : float
        Upper bound for the weight (≤ 1).
    k : float
        Steepness of the sigmoid.
    midpoint : float
        Detection value where the sigmoid reaches 0.5.

    Returns
    -------
    np.ndarray, shape (n_genes,)
        Per‑gene weights ∈ [0, α].
    """
    x = -k * (detection - midpoint)
    x = np.clip(x, -700, 700)            # avoid overflow
    sig = 1.0 / (1.0 + np.exp(x))
    weight = alpha * sig
    return np.clip(weight, 0.0, 1.0)


# ------------------------------------------------------------------
# Main denoising routine
# ------------------------------------------------------------------

def magic_denoise(
    X,
    knn: int = 30,
    t: int = 8,
    n_pca: int = 100,
    solver: str = "exact",
    decay: float = 0.6,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.20,
    min_beta: float = 1e-6,
    alpha: float = 0.70,
    use_sigmoid: bool = True,
    sigmoid_k: float = 20.0,
    sigmoid_mid: float = 0.07,
    scale_features: bool = True,
    robust_scale: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix with an improved MAGIC‑style
    diffusion that respects the Poisson‑norm hard constraint.

    The method follows the “reverse‑normalisation” workflow that
    normalises **after** diffusion, then applies a gene‑wise adaptive
    shrinkage to keep the Poisson loss low.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : graph parameters.
    solver : {"exact", "approximate"}
        Whether to use the exact diffusion operator (recommended for the
        PBMC benchmark) or the Nystrom‑approximate version.
    beta_shrink : float, default 0.20
        Base shrinkage strength for low‑expression genes.
    min_beta : float, default 1e‑6
        Minimal per‑gene β to avoid division‑by‑zero.
    alpha : float, default 0.70
        Upper bound for the per‑gene diffusion weight.
    use_sigmoid, sigmoid_k, sigmoid_mid : controls shape of the
        detection‑based diffusion weight.
    scale_features : bool, default True
        If True, per‑gene scaling (robust or classic) is applied before
        graph construction.
    robust_scale : bool, default True
        Use MAD‑based scaling when ``scale_features`` is True.
    verbose : bool, default False
        Print progress messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣ Variance‑stabilising square‑root transform (Freeman–Tukey)
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣ Optional per‑gene scaling in sqrt‑space
    # ------------------------------------------------------------------
    if scale_features:
        if robust_scale:
            X_scaled, gene_scale = _robust_scale_features(X_sqrt)
        else:
            # Classic (std) scaling
            std = np.std(X_sqrt, axis=0)
            gene_scale = np.where(std > 0, std, 1.0)
            X_scaled = X_sqrt / gene_scale
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣ Build the k‑NN graph on the transformed (scaled) data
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
    diff_op = graph.diff_op            # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣ Choose data matrix for diffusion (exact vs. approximate)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nystrom low‑rank representation
        data = graph.data_nu
    else:
        # Exact – use the data that the graph was built on
        data = graph.data

    # ------------------------------------------------------------------
    # 5️⃣ Diffuse and average over all intermediate steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data_average(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣ Project back to gene space (if approximate) and undo scaling
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # Undo the robust (or classic) per‑gene scaling
    diffused_sqrt = diffused_scaled * gene_scale

    # ------------------------------------------------------------------
    # 7️⃣ Per‑gene diffusion weight based on detection fraction
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)          # (n_genes,)

    if use_sigmoid:
        weight_gene = _sigmoid_gene_weight(
            detection,
            alpha=alpha,
            k=sigmoid_k,
            midpoint=sigmoid_mid,
        )
    else:
        # Power‑law fallback (preserves API)
        weight_gene = alpha * np.power(detection, 1.2)
        weight_gene = np.clip(weight_gene, 0.0, 1.0)

    # ------------------------------------------------------------------
    # 8️⃣ Blend raw and diffused sqrt‑values gene‑wise
    # ------------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 9️⃣ Library‑size normalisation in sqrt‑space (rows → sum = 1)
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt,
        rescale=1.0,
        return_library_size=True,
    )

    # ------------------------------------------------------------------
    # 🔟 Inverse sqrt‑transform + restore original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Adaptive gene‑wise shrinkage of tiny positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        # β_i = β₀·(1 − detection_i) + min_beta  → stronger shrinkage for
        # low‑detection genes, almost none for ubiquitously expressed genes.
        beta_vec = beta_shrink * (1.0 - detection) + min_beta
        if verbose:
            print(
                f"[magic_denoise] Gene‑wise shrinkage (β₀={beta_shrink:.3g}, "
                f"min β={min_beta:.1e})"
            )
        denoised = _shrink_small_values_per_gene(denoised, beta_vec)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
