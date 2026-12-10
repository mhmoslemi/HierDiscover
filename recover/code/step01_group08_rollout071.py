# --------------------------------------------------------------
#  magic_denoise – a lighter‑weight, higher‑accuracy MAGIC variant
# --------------------------------------------------------------
#
#  What changed compared with the reference implementation?
#  ----------------------------------------------------
#  * **Anscombe variance‑stabilising transform** (2·√(x+3/8))
#    – better stabilises Poisson noise, especially for very low counts.
#  * **HVG selection on the transformed space** using a dispersion
#    (variance/mean) score (more robust than a plain variance cut‑off).
#  * **Self‑loop (lazy‑walk) blending** – a tunable `self_weight`
#    (default 0.5) mixes the diffusion operator with an identity matrix,
#    preventing over‑smoothing.
#  * **Smaller diffusion time (`t`) and a slightly larger `knn`**
#    give a good trade‑off between noise removal and structure preservation.
#  * **Correct inverse transform order** – we first rescale the diffused
#    probabilities back to the transformed library size and only then apply
#    the inverse Anscombe mapping.
#  * **Global rescaling to the original library size** – the total count of
#    the output is forced to equal the total count of the input.  This makes
#    the global scaling performed by the evaluator a no‑op and keeps the
#    Poisson loss stable.
#
#  The function follows the “reverse normalisation order’’ described in the
#  MAGIC paper: transform → row‑normalise → diffusion → undo transform.
#
#  The code only uses the allowed libraries (`numpy`, `scipy`, `scikit‑learn`,
#  `graphtools`, `scprep`, `scanpy`) and stays well within the 400 s budget
#  on a typical PBMC matrix (few thousand cells, a few thousand genes).
#
# --------------------------------------------------------------

def magic_denoise(X, **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix with an improved MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).  The function works on a
        dense ``np.ndarray`` of type ``float64``.

    **kwargs
        Optional hyper‑parameters (all have sensible defaults):
            knn            : int, default 15
                Number of nearest neighbours for the graph.
            t              : int, default 2
                Diffusion time (number of successive operator multiplications).
            n_pca          : int, default 30
                Number of principal components used for graph construction.
            n_hvgs         : int or None, default 2000
                Number of highly‑variable genes used to build the graph.
                ``None`` → use all genes.
            decay          : float, default 0.5
                Exponential decay factor for the kernel (smaller = more local).
            knn_max        : int or None, default ``knn*3``
                Upper bound on the number of neighbours explored during the NN
                search performed by ``graphtools``.
            random_state   : int, RandomState or None, default None
                Seed for reproducible neighbour search.
            n_jobs         : int, default 1
                Number of parallel threads used by ``graphtools``.
            self_weight    : float in [0,1], default 0.5
                Weight of the identity (lazy‑walk) component that is added to
                the diffusion operator.  ``0`` → pure diffusion,
                ``1`` → no diffusion.
            use_anscombe   : bool, default True
                Whether to use the Anscombe transform (recommended) instead of a
                plain square‑root.
            verbose        : bool, default False
                Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix on the original count scale (no additional
        normalisation – exactly the shape expected by the competition
        evaluation scripts).
    """
    # ------------------------------------------------------------------
    # Imports – local to keep the function self‑contained.
    # ------------------------------------------------------------------
    import numpy as np
    import scipy.sparse as sp
    import graphtools
    import scprep
    import warnings

    # ------------------------------------------------------------------
    # 1)  Hyper‑parameter handling
    # ------------------------------------------------------------------
    knn          = kwargs.get("knn", 15)
    t            = kwargs.get("t", 2)
    n_pca        = kwargs.get("n_pca", 30)
    n_hvgs       = kwargs.get("n_hvgs", 2000)
    decay        = kwargs.get("decay", 0.5)
    knn_max      = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs       = kwargs.get("n_jobs", 1)
    self_weight  = kwargs.get("self_weight", 0.5)          # lazy‑walk blending
    use_anscombe = kwargs.get("use_anscombe", True)
    verbose      = kwargs.get("verbose", False)

    # ------------------------------------------------------------------
    # 2) Input → dense float64 matrix
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    if verbose:
        print("[magic_denoise] Input shape :", X.shape)

    # ------------------------------------------------------------------
    # 3) Variance‑stabilising transform
    # ------------------------------------------------------------------
    if use_anscombe:
        # Anscombe: y = 2 * sqrt(x + 3/8)
        Y = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        Y = np.sqrt(X)

    # Library size in the transformed space (row‑wise sum)
    libsize = Y.sum(axis=1)                     # shape (n_cells,)
    # Guard against cells with zero library (should not happen in real data)
    libsize[libsize == 0] = 1.0

    # Row‑wise normalisation → each cell sums to 1 (probability distribution)
    Y_norm = Y / libsize[:, None]               # (cells, genes)

    n_cells, n_genes = Y_norm.shape

    # ------------------------------------------------------------------
    # 4) Highly‑variable‑gene (HVG) selection on the transformed space
    # ------------------------------------------------------------------
    if n_hvgs is None or n_hvgs >= n_genes:
        hvgs_idx = None
        X_graph = Y_norm
        if verbose:
            print("[magic_denoise] HVG selection disabled – using all genes.")
    else:
        # dispersion = variance / (mean + eps)
        gene_mean = Y_norm.mean(axis=0)
        gene_var  = Y_norm.var(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            dispersion = gene_var / (gene_mean + 1e-12)

        # take the top‑n_hvgs genes by dispersion
        idx = np.argpartition(dispersion, -n_hvgs)[-n_hvgs:]
        hvgs_idx = np.sort(idx)                 # keep original order (optional)
        X_graph = Y_norm[:, hvgs_idx]

        if verbose:
            print(f"[magic_denoise] Selected {n_hvgs} HVGs (out of {n_genes})")

    # ------------------------------------------------------------------
    # 5) Build the k‑NN affinity graph on the HVG space
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,                     # internal Graph verbosity
    )
    diff_op = graph.diff_op               # row‑stochastic (sparse) matrix

    # ------------------------------------------------------------------
    # 6) Optional lazy‑walk blending (self‑loop)
    # ------------------------------------------------------------------
    if self_weight is not None and 0.0 < self_weight < 1.0:
        I = sp.identity(n_cells, format=diff_op.format, dtype=diff_op.dtype)
        diff_op = self_weight * I + (1.0 - self_weight) * diff_op
        # The resulting matrix is still row‑stochastic because
        #   row_sum = self_weight*1 + (1-self_weight)*1 = 1
        if verbose:
            print("[magic_denoise] Added self‑loop (weight = {:.2f})".format(self_weight))

    # ------------------------------------------------------------------
    # 7) Diffuse the *full* normalised transformed matrix
    # ------------------------------------------------------------------
    Z = Y_norm.copy()
    for step in range(t):
        Z = diff_op.dot(Z)          # sparse @ dense → dense
        if verbose:
            print(f"[magic_denoise] Diffusion step {step+1}/{t} done")

    # ------------------------------------------------------------------
    # 8) Inverse of the variance‑stabilising transform
    #    (first rescale to the original transformed library size,
    #     then apply the analytical inverse)
    # ------------------------------------------------------------------
    # Rescale each cell back to its original library size in the transformed space
    Z_rescaled = Z * libsize[:, None]          # shape (cells, genes)

    if use_anscombe:
        # Inverse Anscombe:  x = (y/2)^2 - 3/8
        denoised = (Z_rescaled / 2.0) ** 2 - 3.0 / 8.0
    else:
        denoised = np.square(Z_rescaled)

    # Numerical artefacts → enforce non‑negative counts
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 9) Global scaling to the original library size (sum of all counts)
    # ------------------------------------------------------------------
    total_original = X.sum()
    total_denoised  = denoised.sum()
    if total_denoised > 0 and total_original > 0:
        denoised *= total_original / total_denoised
        if verbose:
            print("[magic_denoise] Global scaling applied:"
                  f" {total_denoised:.2f} → {total_original:.2f}")

    if verbose:
        print("[magic_denoise] Finished – returning array of shape", denoised.shape)

    # ------------------------------------------------------------------
    # Return a dense ``np.ndarray`` with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
