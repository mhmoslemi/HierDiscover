# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (v3)
# --------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools

# ----------------------------------------------------------------------
# Helper functions (top‑level – required by the rules)
# ----------------------------------------------------------------------


def _scale_features(X: np.ndarray, eps: float = 1e-12):
    """
    Scale each column (gene) to unit standard deviation.
    Zero‑variance columns keep a scale of 1.

    Returns
    -------
    X_scaled : np.ndarray
        Scaled matrix.
    scale   : np.ndarray
        Vector of scaling factors (length = n_genes).
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data_average(data, diff_op, n_iter: int):
    """
    Apply the diffusion operator ``diff_op`` repeatedly ``n_iter`` times and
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


def _shrink_small_values_per_gene(X: np.ndarray, beta: np.ndarray):
    """
    Gene‑wise compression of tiny positive entries.
    For each entry ``x>0`` the map  x → x²/(x+β_g)  is applied,
    where β_g is a (positive) shrinkage strength specific to gene *g*.

    Parameters
    ----------
    X    : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : np.ndarray
        1‑D array of length n_genes (β per gene). Must be >0.

    Returns
    -------
    np.ndarray
        Matrix with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    beta = np.asarray(beta, dtype=np.float64)

    # reshape for broadcasting (1, n_genes)
    if beta.ndim == 1:
        beta = beta[np.newaxis, :]

    # apply the transformation only to positive entries
    out = np.where(X > 0, X * X / (X + beta), 0.0)
    return out


# ----------------------------------------------------------------------
# Main denoising function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.15,
    alpha: float = 0.4,
    gamma: float = 1.0,
    cv_weight: float = 0.0,
    scale_features: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion
    that respects the *reverse* normalisation protocol (Freeman‑Tukey
    square‑root transform, diffusion, and proper back‑transformation).

    The implementation introduces three targeted improvements:
      1. Correct back‑transformation using the original √‑library size.
      2. Gene‑wise adaptive diffusion weights that can also exploit the
         coefficient‑of‑variation (controlled by ``cv_weight``).
      3. Gene‑specific shrinkage of tiny positive values (β inversely
         proportional to gene detection) – critical for the Poisson
         constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (identical to the
        original MAGIC implementation).

    beta_shrink : float, default 0.15
        Base strength of the post‑processing shrinkage. Set to 0 to
        disable shrinkage completely.

    alpha : float, default 0.4
        Upper bound for the detection‑driven diffusion weight
        (0 → no diffusion, 1 → full diffusion).

    gamma : float, default 1.0
        Exponent shaping the dependence of the weight on detection.

    cv_weight : float, default 0.0
        Additional weight proportional to the coefficient‑of‑variation
        of the √‑transformed data. Set >0 to give highly variable genes
        a modest extra diffusion boost.

    scale_features : bool, default True
        If True, each gene is scaled to unit variance in the √‑space
        before graph construction.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Freeman–Tukey √‑transform  (sqrt(x + ½))
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Gene‑wise detection fraction and CV (used later for weighting)
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)                # shape (n_genes,)
    mean_sqrt = X_sqrt.mean(axis=0)
    std_sqrt = X_sqrt.std(axis=0)
    cv = std_sqrt / (mean_sqrt + 1e-12)                # coefficient of variation

    # ------------------------------------------------------------------
    # 3️⃣  Optional per‑gene scaling (unit variance) in √‑space
    # ------------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(X_sqrt.shape[1], dtype=np.float64)

    # ------------------------------------------------------------------
    # 4️⃣  Build the k‑NN graph on the (scaled) data
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 5️⃣  Choose the matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse and average over ``t`` steps
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data_average(data, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Project back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 8️⃣  Undo gene‑wise scaling (back to √‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale  # broadcast over columns

    # ------------------------------------------------------------------
    # 9️⃣  Compute the adaptive per‑gene diffusion weight
    # ------------------------------------------------------------------
    # detection‑driven component
    alpha = float(alpha)
    alpha = np.clip(alpha, 0.0, 1.0)
    gamma = float(gamma)
    gamma = max(gamma, 0.0)

    weight_gene = alpha * np.power(detection, gamma)   # shape (n_genes,)

    # optional CV‑driven component
    if cv_weight:
        cv_min, cv_max = cv.min(), cv.max()
        if cv_max - cv_min > 0:
            cv_norm = (cv - cv_min) / (cv_max - cv_min + 1e-12)
        else:
            cv_norm = np.zeros_like(cv)
        weight_gene += cv_weight * cv_norm

    weight_gene = np.clip(weight_gene, 0.0, 1.0)      # keep in [0,1]

    # ------------------------------------------------------------------
    # 🔟  Blend raw and diffused √‑values gene‑wise
    # ------------------------------------------------------------------
    # broadcasting weight_gene (1, n_genes) across the cell axis
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Reverse normalisation – keep the *original* √‑library size
    # ------------------------------------------------------------------
    # Original √‑library size (one value per cell)
    orig_libsize_sqrt = X_sqrt.sum(axis=1)            # shape (n_cells,)

    # Row‑wise normalisation to unit sum (no rescaling needed – target_sum = 1)
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # Re‑insert the original √‑library size before undoing the √‑transform
    z_reconstructed = blended_norm * orig_libsize_sqrt[:, None]

    # Inverse Freeman–Tukey transform  (x ≈ z² − ½)
    denoised = np.square(z_reconstructed) - offset
    np.maximum(denoised, 0, out=denoised)            # clip negative artefacts

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Gene‑specific shrinkage of tiny positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        # For genes that were never detected we shrink extremely aggressively
        eps = 1e-12
        detection_adj = np.maximum(detection, eps)
        beta_vec = beta_shrink / detection_adj          # larger β → stronger compression
        if verbose:
            print(f"[magic_denoise] Applying gene‑wise shrinkage (beta_shrink={beta_shrink:.3g})")
        denoised = _shrink_small_values_per_gene(denoised, beta_vec)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Return dense array with the same shape as the input
    # ------------------------------------------------------------------
    return denoised
