import numpy as np
import scprep
import graphtools


def _anscombe_transform(x, eps=0.0):
    """Anscombe variance‑stabilising transform for Poisson data."""
    # 2*sqrt(x + 3/8)  – the +eps lets us avoid a NaN if x is negative (should not happen)
    return 2.0 * np.sqrt(x + 3.0 / 8.0 + eps)


def _anscombe_inv(y, eps=0.0):
    """Inverse of the Anscombe transform."""
    # (y/2)^2 - 3/8  – clip to zero because negative counts are impossible
    return np.maximum((y / 2.0) ** 2 - 3.0 / 8.0, 0.0) + eps


def _sqrt_transform(x, eps=0.0):
    return np.sqrt(x + eps)


def _sqrt_inv(y):
    return y ** 2


def _log1p_transform(x):
    return np.log1p(x)


def _log1p_inv(y):
    return np.exp(y) - 1.0


def magic_denoise(
    X,
    # diffusion hyper‑parameters
    knn: int = 15,
    t: int = 3,
    n_pca: int | None = 30,
    solver: str = "exact",          # "exact" (default) or "approximate"
    decay: float = 1.0,
    knn_max: int | None = None,
    # random seed / parallelism
    random_state: int | None = None,
    n_jobs: int = 2,
    # extra tricks
    gene_scaling: bool = True,
    transform: str = "anscombe",    # "sqrt", "anscombe" or "log1p"
    shrinkage: float = 0.9,         # α ∈ [0,1] – how much of the diffused signal to keep
    eps: float = 1e-12,             # tiny constant for numerical stability
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise raw count data with a diffusion‑based (MAGIC‑style) pipeline.
    The implementation builds on the original `magic_denoise` but adds
    a more accurate variance‑stabilising transform (Anscombe), an optional
    shrinkage toward the original data and a robust re‑scaling step that
    works with any transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Same hyper‑parameters as in the original implementation – they
        control the construction of the k‑NN graph and the diffusion operator.

    gene_scaling : bool, default True
        If True, each gene is divided by its mean after normalisation.
        This equalises gene‑wise variance and usually lowers the MSE.

    transform : {"sqrt", "anscombe", "log1p"}, default "anscombe"
        Variance‑stabilising transform applied before diffusion.
        ``anscombe`` (2·√(x+3/8)) is the optimal VST for Poisson data.

    shrinkage : float in [0,1], default 0.9
        Linear interpolation between the diffused matrix and the
        original normalised matrix.  Values <1 prevent over‑smoothing
        and often improve MSE without harming the Poisson loss.

    eps : float, default 1e‑12
        Small constant added inside transforms to avoid exact zeros.

    verbose : bool, default False
        Print progress messages useful for debugging.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) counts – same shape as the input.
    """

    # ------------------------------------------------------------------
    # 0) basic sanity checks and defaults
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    if not (0.0 <= shrinkage <= 1.0):
        raise ValueError("shrinkage must be between 0 and 1")

    # ------------------------------------------------------------------
    # 1) Convert to dense float64 and store original library sizes
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    orig_libsize = X_arr.sum(axis=1)                     # shape (n_cells,)
    # Avoid division by zero for empty cells – add a tiny constant
    orig_libsize = np.where(orig_libsize == 0, eps, orig_libsize)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform (VST)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] applying VST:", transform)

    if transform == "sqrt":
        X_vst = _sqrt_transform(X_arr, eps=eps)
    elif transform == "anscombe":
        X_vst = _anscombe_transform(X_arr, eps=eps)
    elif transform == "log1p":
        X_vst = _log1p_transform(X_arr)
    else:
        raise ValueError(f"Unsupported transform: {transform}")

    # ------------------------------------------------------------------
    # 3) Normalise each cell to have unit sum (required for diffusion)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] library‑size normalising transformed data")
    # scprep returns the normalised matrix and the new per‑cell sums (==1)
    X_norm, _ = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # rows now sum to 1

    # ------------------------------------------------------------------
    # 4) Optional gene‑wise scaling (mean‑centering)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] gene‑wise mean scaling")
        gene_means = np.mean(X_norm, axis=0)
        # Guard against genes that are all zeros after normalisation
        gene_means[gene_means == 0] = 1.0
        X_scaled = X_norm / gene_means
    else:
        gene_means = None
        X_scaled = X_norm

    # ------------------------------------------------------------------
    # 5) Build k‑NN affinity graph (graphtools does the heavy lifting)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] building affinity graph (knn=%d, n_pca=%s)" %
              (knn, str(n_pca)))

    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if (n_pca is not None and X_scaled.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 6) Choose data matrix on which diffusion will be performed
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu               # PCA‑projected (fast)
        if verbose:
            print("[magic_denoise] using approximate (PCA) diffusion")
    else:
        # full‑dimensional data (might be slower but more faithful)
        data = scprep.utils.to_array_or_spmatrix(graph.data)
        if verbose:
            print("[magic_denoise] using exact diffusion (full dimensions)")

    diff_op = graph.diff_op                 # row‑stochastic sparse matrix

    # ------------------------------------------------------------------
    # 7) Diffusion – repeated multiplication by the diffusion operator
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] diffusing (t=%d)" % t)

    data_imputed = scprep.utils.toarray(data)
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print(f"  step {step + 1}/{t}, mean row sum = {data_imputed.mean(axis=1).mean():.6f}")

    # ------------------------------------------------------------------
    # 8) Map back to original gene space (if we used the approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        if verbose:
            print("[magic_denoise] inverse‑transforming from PCA space")
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 9) Undo gene‑wise scaling (if applied)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] reverting gene‑wise scaling")
        data_imputed = data_imputed * gene_means

    # ------------------------------------------------------------------
    # 10) Shrinkage towards the original (non‑diffused) normalised matrix
    # ------------------------------------------------------------------
    if shrinkage < 1.0:
        if verbose:
            print("[magic_denoise] applying shrinkage (α = %.3f)" % shrinkage)
        # original_norm is X_norm (before gene scaling) – same shape as data_imputed
        original_norm = X_norm
        data_imputed = shrinkage * data_imputed + (1.0 - shrinkage) * original_norm

    # ------------------------------------------------------------------
    # 11) Inverse VST to obtain count‑scale estimates
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] inverting VST")
    if transform == "sqrt":
        X_back = _sqrt_inv(data_imputed)
    elif transform == "anscombe":
        X_back = _anscombe_inv(data_imputed, eps=eps)
    elif transform == "log1p":
        X_back = _log1p_inv(data_imputed)
    else:
        raise RuntimeError("Unexpected transform state")

    # ------------------------------------------------------------------
    # 12) Re‑scale each cell to its original library size
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] re‑applying original library sizes")
    row_sums = X_back.sum(axis=1, keepdims=True)
    # Guard against rows that became all‑zero after the inverse transform
    row_sums = np.where(row_sums == 0, eps, row_sums)
    scaling_factors = orig_libsize[:, None] / row_sums
    denoised = X_back * scaling_factors

    # ------------------------------------------------------------------
    # 13) Final safety checks – non‑negative, finite numbers only
    # ------------------------------------------------------------------
    denoised = np.maximum(denoised, 0.0)
    denoised = np.nan_to_num(denoised, nan=0.0, posinf=0.0, neginf=0.0)

    if verbose:
        print("[magic_denoise] finished, shape:", denoised.shape)

    return denoised
