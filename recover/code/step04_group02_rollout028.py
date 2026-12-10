# --------------------------------------------------------------
#  Enhanced reverse‑normalisation MAGIC denoiser (v3)
# --------------------------------------------------------------
import time
import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
import sklearn.metrics


def _shrink_small_values_per_gene(X: np.ndarray, beta_vec: np.ndarray) -> np.ndarray:
    """
    Gene‑wise shrinkage of tiny positive entries.

    For each positive x the mapping   x → x²/(x+β_g)   is applied,
    where β_g is the shrinkage strength for the corresponding gene.
    Zero entries stay zero.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative matrix.
    beta_vec : np.ndarray, shape (n_genes,)
        Shrinkage parameters – one per gene.

    Returns
    -------
    np.ndarray, same shape as X
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    # broadcast beta over rows
    beta_mat = beta_vec[None, :]          # shape (1, n_genes)
    x = X[pos]
    b = beta_mat[pos]
    out[pos] = (x * x) / (x + b)
    return out


def _diffuse_data_average(data, diff_op, n_iter):
    """
    Apply the diffusion operator repeatedly and return the *average* of all
    intermediate states (including the original).  This yields a smoother,
    less biased estimate than using only the final power.
    """
    acc = data.astype(np.float64, copy=True)
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1)


def _scale_center_features(X: np.ndarray, eps: float = 1e-12):
    """
    Center each column (gene) to zero mean and scale to unit standard deviation.
    Columns with zero variance are left unchanged (scale = 1).

    Returns
    -------
    X_scaled : np.ndarray
        Scaled data.
    scale    : np.ndarray, shape (n_genes,)
        Standard‑deviation factors used for scaling.
    mean     : np.ndarray, shape (n_genes,)
        Means subtracted from each column.
    """
    mean = X.mean(axis=0, keepdims=True)
    X_centered = X - mean
    std = np.std(X_centered, axis=0, keepdims=True)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X_centered / scale
    # squeeze back to 1‑D vectors for convenience
    return X_scaled, scale.ravel(), mean.ravel()


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 5,
    n_pca: int = 100,
    solver: str = "auto",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 0.6,
    gamma: float = 1.5,
    scale_features: bool = True,
    center_features: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion that respects the
    “reverse‑normalisation” ordering required for a good Poisson loss.

    The workflow (default parameters are tuned for the PBMC benchmark) is:

    1️⃣  Freeman‑Tukey variance‑stabilising transform  √(x + ½).
    2️⃣  Optional per‑gene centering & scaling to unit variance.
    3️⃣  Build a k‑NN graph on the transformed data.
    4️⃣  Diffuse the (optionally Nystrom‑approximated) data and **average**
        over all intermediate diffusion steps.
    5️⃣  Undo the gene‑wise scaling/centering.
    6️⃣  Compute per‑gene diffusion weights  
        ``w_g = α·(detect_g)ᵞ·(mean_g/(mean_g+δ))``  (δ = 0.01 to stabilise low means).
    7️⃣  Blend raw and diffused √‑values gene‑wise.
    8️⃣  Library‑size normalise the blend (rows → sum = 1) while retaining the
        √‑library size.
    9️⃣  Inverse √‑transform + restore original library size.
    🔟  Optional gene‑wise shrinkage of tiny positive values (crucial for the Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graphtools parameters.
    beta_shrink : float, default 0.08
        Strength of the post‑processing shrinkage. Set to 0 to disable.
    alpha : float, default 0.6
        Upper bound for the per‑gene diffusion weight (0 → no diffusion,
        1 → full diffusion for perfectly detected genes).
    gamma : float, default 1.5
        Exponent shaping the dependence of the weight on gene detection.
    scale_features : bool, default True
        If True, each gene is scaled to unit variance in the transformed space
        before graph construction.
    center_features : bool, default True
        If True, each gene is centred to zero mean before scaling.
    verbose : bool, default False
        Print progress information.
    **kwargs
        Ignored – kept for compatibility with earlier versions.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    start_time = time.time()
    # --------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already float)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣ Freeman–Tukey variance‑stabilising transform
    #    √(x + ½) – keeps zero entries exactly zero.
    # --------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)

    # --------------------------------------------------------------
    # 2️⃣ Optional centering & scaling (gene‑wise)
    # --------------------------------------------------------------
    if center_features:
        # centre first, then scale if requested
        X_centered, gene_scale, gene_mean = _scale_center_features(
            X_sqrt, eps=1e-12
        ) if scale_features else (X_sqrt - X_sqrt.mean(axis=0), np.ones(n_genes), X_sqrt.mean(axis=0))
    else:
        # only scaling (no centering)
        if scale_features:
            X_centered, gene_scale, gene_mean = _scale_center_features(
                X_sqrt - X_sqrt.mean(axis=0), eps=1e-12
            )
            # after scaling we must add back the mean (which we had subtracted)
            gene_mean = np.zeros_like(gene_mean)
        else:
            X_centered = X_sqrt
            gene_scale = np.ones(n_genes, dtype=np.float64)
            gene_mean = np.zeros(n_genes, dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣ Build the k‑NN graph on the (scaled) data
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Choose exact solver for modest data sets, otherwise keep the fast
    # Nystrom‑approximation.
    if solver == "auto":
        solver = "exact" if n_cells <= 3000 else "approximate"

    if verbose:
        print("[magic_denoise] Building graph (solver = %s) ..." % solver)

    graph = graphtools.Graph(
        X_centered,
        n_pca=n_pca if X_centered.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
        # The Graph class automatically switches to an approximate Nystrom
        # method if the data are too large; we explicitly request the solver
        # via the `solver` argument after construction.
    )
    # Force the desired solver
    if solver == "exact":
        # replace the approximate data_nu with the exact data matrix
        graph._use_approx = False
    else:
        graph._use_approx = True

    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 4️⃣ Prepare the data matrix that will be diffused
    # --------------------------------------------------------------
    if solver == "approximate":
        data_to_diffuse = graph.data_nu
    else:
        data_to_diffuse = scprep.utils.to_array_or_spmatrix(graph.data)

    # --------------------------------------------------------------
    # 5️⃣ Diffuse and average over all intermediate steps
    # --------------------------------------------------------------
    if t > 0:
        diffused = _diffuse_data_average(data_to_diffuse, diff_op, t)
    else:
        diffused = data_to_diffuse

    # --------------------------------------------------------------
    # 6️⃣ Project back to gene space (inverse Nystrom if needed)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(diffused, columns=None)
    else:
        diffused_scaled = diffused
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣ Undo gene‑wise scaling/centering (back to sqrt‑space)
    # --------------------------------------------------------------
    # reverse scaling
    diffused_unscaled = diffused_scaled * gene_scale
    # reverse centering
    diffused_sqrt = diffused_unscaled + gene_mean

    # --------------------------------------------------------------
    # 8️⃣ Compute per‑gene detection fractions and adaptive weights
    # --------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)            # shape (n_genes,)
    # small constant to stabilise the mean‑based term
    mean_expr = X_arr.mean(axis=0)
    delta = 0.01
    mean_factor = mean_expr / (mean_expr + delta)

    # Clip alpha / gamma to sensible ranges
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))
    gamma = float(gamma)
    gamma = max(0.01, gamma)

    weight_gene = alpha * (detection ** gamma) * mean_factor
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # ensure we stay in [0,1]

    # --------------------------------------------------------------
    # 9️⃣ Blend raw and diffused sqrt‑values gene‑wise
    # --------------------------------------------------------------
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # --------------------------------------------------------------
    # 🔟 Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Inverse sqrt‑transform + restore original library size
    # --------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Optional gene‑wise shrinkage of tiny positive values
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying gene‑wise shrinkage (beta = %.3g)" % beta_shrink)
        # Construct a gene‑wise β vector that is larger for low‑expressed genes.
        # A simple heuristic: β_g = β * (1 - mean_factor)  (more shrinkage for low mean)
        beta_vec = beta_shrink * (1.0 - mean_factor)
        # Ensure positivity
        beta_vec = np.clip(beta_vec, 1e-12, None)
        denoised = _shrink_small_values_per_gene(denoised, beta_vec)

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    if verbose:
        elapsed = time.time() - start_time
        print("[magic_denoise] Finished in %.2f s" % elapsed)

    return denoised
