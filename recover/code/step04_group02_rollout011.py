# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (v3)
# --------------------------------------------------------------
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
import sklearn.metrics


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    Transformation:  x → x² / (x + β)   (β > 0)

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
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


def _diffuse_data_average(data, diff_op, n_iter):
    """
    Apply the diffusion operator ``diff_op`` repeatedly ``n_iter`` times and
    return the *average* of all intermediate states (including the original).
    This yields a smoother estimate than using only the final power.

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


def _scale_features_mad(X: np.ndarray, eps: float = 1e-12):
    """
    Scale each column (gene) to unit median‑absolute‑deviation (MAD).
    Zero‑MAD columns are left unchanged (scale = 1).

    Returns
    -------
    X_scaled : np.ndarray
        Scaled matrix.
    scale : np.ndarray
        Vector of scaling factors (length = n_genes).
    """
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0)
    scale = np.ones_like(mad, dtype=np.float64)
    good = mad > eps
    scale[good] = mad[good]
    X_scaled = X / scale
    return X_scaled, scale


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
    scale_features: bool = True,
    w_min: float = 0.05,
    multi_scale: bool = True,
    t_long: int = None,
    transform: str = "sqrt",  # "sqrt" or "ft"
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    reverse normalisation, robust scaling and adaptive per‑gene blending.

    The pipeline (default parameters tuned for the PBMC benchmark) is:

    1️⃣  Variance‑stabilising transform – √(x+½) (or Freeman‑Tukey).  
    2️⃣  Optional per‑gene MAD scaling.  
    3️⃣  Build a k‑NN graph on the transformed data.  
    4️⃣  Diffuse the (optionally Nystrom‑approximated) data.  
        *If ``multi_scale=True`` the diffusion is performed at two depths (``t`` and ``t_long``) and averaged.*  
    5️⃣  Undo the gene‑wise scaling.  
    6️⃣  Compute a per‑gene, detection‑ and expression‑aware weight.  
    7️⃣  Blend raw and diffused transformed values gene‑wise.  
    8️⃣  Library‑size normalise (rows → sum = 1) while retaining the √‑library size.  
    9️⃣  Inverse √‑transform + restore original library size.  
    🔟  Optional shrinkage of tiny positive values (helps the Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph parameters.
    beta_shrink : float, default 0.15
        Strength of the post‑processing shrinkage.  Set to 0 to disable.
    alpha, gamma : float
        Controls the adaptive diffusion weight (see paper).
    scale_features : bool, default True
        If True, each gene is scaled to unit MAD before graph construction.
    w_min : float, default 0.05
        Minimum diffusion weight for any gene – guarantees a small amount of smoothing
        for very rare transcripts.
    multi_scale : bool, default True
        Perform a second diffusion with a larger number of steps (`t_long`) and average.
    t_long : int or None
        Number of diffusion steps for the long run.  If ``None``, it is set to ``t+2``.
    transform : {"sqrt", "ft"}, default "sqrt"
        Variant of variance‑stabilising transform:
        * ``sqrt`` – √(x+½) (default).
        * ``ft``   – Freeman‑Tukey, √x + √(x+1).
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for compatibility with earlier versions.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣ Variance‑stabilising transform
    # --------------------------------------------------------------
    if transform == "ft":
        # Freeman‑Tukey: sqrt(x) + sqrt(x+1)
        X_trans = np.sqrt(X_arr) + np.sqrt(X_arr + 1.0)
    else:  # default 'sqrt'
        X_trans = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 2️⃣ Optional per‑gene robust scaling (MAD)
    # --------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features_mad(X_trans)
    else:
        X_scaled = X_trans
        gene_scale = np.ones(X_trans.shape[1], dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣ Build the k‑NN graph on the (scaled) data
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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 4️⃣ Prepare the data matrix that will be diffused
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣ Diffuse (optionally at two scales) and average
    # --------------------------------------------------------------
    # short diffusion
    if t > 0:
        diff_short = _diffuse_data_average(data, diff_op, t)
    else:
        diff_short = data

    if multi_scale:
        # determine a longer diffusion depth
        if t_long is None:
            t_long = t + 2
        if t_long <= 0:
            diff_long = data
        else:
            diff_long = _diffuse_data_average(data, diff_op, t_long)
        # simple average of the two scales (equal weighting)
        diffused = (diff_short + diff_long) / 2.0
    else:
        diffused = diff_short

    # --------------------------------------------------------------
    # 6️⃣ Project back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(diffused, columns=None)
    else:
        diffused_scaled = diffused
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣ Undo gene‑wise scaling (back to transformed space)
    # --------------------------------------------------------------
    diffused_trans = diffused_scaled * gene_scale  # broadcast over columns

    # --------------------------------------------------------------
    # 8️⃣ Compute per‑gene detection fractions and mean expression
    # --------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)            # shape (n_genes,)
    mean_trans = X_trans.mean(axis=0)               # mean of transformed values
    global_mean = np.mean(mean_trans) + 1e-12      # avoid division by zero

    # --------------------------------------------------------------
    # 9️⃣ Adaptive diffusion weight per gene
    # --------------------------------------------------------------
    # bound alpha / gamma
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))
    gamma = float(gamma)
    gamma = max(1e-12, gamma)

    # weight based on detection and mean expression, with a small floor
    weight_gene = w_min + (1.0 - w_min) * alpha * (detection ** gamma) * (mean_trans / (mean_trans + global_mean))
    weight_gene = np.clip(weight_gene, w_min, 1.0)   # stays inside [w_min, 1]

    # --------------------------------------------------------------
    # 1️⃣0️⃣ Blend raw and diffused transformed values gene‑wise
    # --------------------------------------------------------------
    blended_trans = (1.0 - weight_gene) * X_trans + weight_gene * diffused_trans

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_trans, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Inverse transform + restore original library size
    # --------------------------------------------------------------
    if transform == "ft":
        # Inverse Freeman‑Tukey does not have a closed‑form; we simply square the
        # normalized values and rescale – this is the same trick used for the sqrt‑case.
        # The extra sqrt‑library size factor compensates for the original forward FT.
        denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    else:
        # inverse of sqrt(x + 0.5) ≈ (x)^2 – 0.5, but we keep the +0.5 correction
        # minimal to avoid negative values.  The original MAGIC implementation squares
        # and multiplies by the sqrt library size.
        denoised = np.square(blended_norm) * libsize_sqrt[:, None]

    # Remove any tiny negative artefacts (should not happen, but be safe)
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Optional shrinkage of tiny positive values (crucial for Poisson)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (beta = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
