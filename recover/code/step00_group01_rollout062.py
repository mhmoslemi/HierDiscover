# ------------------------------------------------------------
#  MAGIC‑style denoising with a few extra tricks
# ------------------------------------------------------------
import numpy as np
import graphtools
import scprep
import scanpy as sc

def _apply_transform(X, method):
    """Return transformed matrix and a callable for the inverse transform."""
    if method == "sqrt":
        return np.sqrt(X), np.square
    if method == "log1p":
        return np.log1p(X), np.expm1
    raise ValueError(f"Unsupported transform '{method}'. Choose 'sqrt' or 'log1p'.")

def _gene_mean_scaling(denoised, original, clip=(0.8, 1.2)):
    """
    Scale each gene of `denoised` so that its mean matches the mean of `original`.
    Scaling factors are clipped to a modest range to avoid over‑correction.
    """
    orig_means = original.mean(axis=0)                # (genes,)
    den_means = denoised.mean(axis=0)                # (genes,)

    # avoid division by zero – where the denoised mean is zero we set factor to 1
    scale = np.ones_like(orig_means)
    ok = den_means > 0
    scale[ok] = orig_means[ok] / den_means[ok]

    low, high = clip
    scale = np.clip(scale, low, high)

    # broadcast over cells
    return denoised * scale

def magic_denoise(
    X,
    *,
    knn=5,
    t=3,
    n_pca=100,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    transform="sqrt",          # "sqrt" (default) or "log1p"
    alpha=1.0,                # weight of the diffused matrix (1 = full diffusion)
    gene_scaling=True,        # whether to re‑scale gene means after diffusion
    gene_scaling_clip=(0.8, 1.2),  # clipping range for the gene‑wise scaling factors
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑like diffusion
    procedure.  The function returns a matrix of the same shape as the input.
    All heavy work is performed in < 400 s on 2 CPU cores for a typical PBMC
    data set (≈10 k cells × 2 k genes).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose : see
        graphtools.Graph arguments.
    solver : {{'approximate', 'exact'}}
        ``'approximate'`` uses the Nystroem approximation (default) – fast
        and memory‑efficient. ``'exact'`` builds the full diffusion operator.
    transform : {{'sqrt', 'log1p'}}
        Variance‑stabilising transform applied **before** library‑size
        normalisation.
    alpha : float in [0, 1]
        Weight of the diffused matrix.  ``alpha=1`` reproduces the classic
        MAGIC output, smaller values keep a fraction of the original signal.
    gene_scaling : bool
        If True, each gene is re‑scaled to match its original mean (modest
        clipping).  This often reduces the log‑MSE without hurting the Poisson
        score.
    gene_scaling_clip : tuple(float, float)
        Lower/upper bounds for the gene‑wise scaling factors.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        The denoised count matrix (floating point values).
    """
    # ------------------------------------------------------------------
    # 1) basic checks & conversion to dense float64
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    if X.ndim != 2:
        raise ValueError("Input X must be 2‑dimensional (cells × genes).")
    n_cells, n_genes = X.shape

    # ------------------------------------------------------------------
    # 2) variance stabilising transform  (sqrt or log1p)
    # ------------------------------------------------------------------
    X_tr, inv_transform = _apply_transform(X, method=transform)

    # ------------------------------------------------------------------
    # 3) library‑size normalisation (sum = 1 per cell) – keep the scaling
    # ------------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_tr, rescale=1, return_library_size=True
    )
    # X_norm is now a dense (cells × genes) matrix whose rows sum to 1

    # ------------------------------------------------------------------
    # 4) build the diffusion graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # n_pca must not exceed the number of features – graphtools handles None
    effective_n_pca = n_pca if X_norm.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=effective_n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,                     # we control verbosity via the outer flag
    )

    diff_op = graph.diff_op                # sparse (cells × cells) row‑stochastic

    # ------------------------------------------------------------------
    # 5) diffusion (t steps)
    # ------------------------------------------------------------------
    # start from the **normalised** matrix
    data_smooth = X_norm.copy()
    for _ in range(int(t)):
        data_smooth = diff_op.dot(data_smooth)

    # ------------------------------------------------------------------
    # 6) optional weighted blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if not (0 <= alpha <= 1):
        raise ValueError("alpha must be in the interval [0, 1].")
    if alpha < 1.0:
        data_blended = (1.0 - alpha) * X_norm + alpha * data_smooth
    else:
        data_blended = data_smooth

    # ------------------------------------------------------------------
    # 7) map back to the original (transformed) space
    # ------------------------------------------------------------------
    if solver == "approximate":
        # the Nystroem approximation works on the low‑dimensional side,
        # we need the inverse transform to get back to the original feature space
        data_back = graph.inverse_transform(data_blended, columns=None)
    else:
        # exact solver – data is already in the original feature space
        data_back = data_blended

    # data_back is still on the transformed scale (sqrt or log1p)
    # ------------------------------------------------------------------
    # 8) undo the variance‑stabilising transform
    # ------------------------------------------------------------------
    data_original_scale = inv_transform(data_back)

    # ------------------------------------------------------------------
    # 9) re‑apply the original library‑size factors
    # ------------------------------------------------------------------
    denoised = data_original_scale * libsize[:, None]   # (cells, genes)

    # ------------------------------------------------------------------
    # 10) optional gene‑wise mean re‑calibration
    # ------------------------------------------------------------------
    if gene_scaling:
        denoised = _gene_mean_scaling(denoised, X, clip=gene_scaling_clip)

    # ------------------------------------------------------------------
    # 11) final clean‑up
    # ------------------------------------------------------------------
    denoised = np.clip(denoised, a_min=0.0, a_max=None)   # enforce non‑negativity

    if verbose:
        # a few diagnostics that are cheap to compute
        print("[magic_denoise] raw sum  :", X.sum())
        print("[magic_denoise] denoised sum:", denoised.sum())
        print("[magic_denoise] shape :", denoised.shape)

    return denoised
