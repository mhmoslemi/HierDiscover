def magic_denoise(X, **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion
    (MAGIC‑like) approach that respects the “reverse‑normalisation”
    insight (denoise first, normalize afterwards).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, optional (default=10)
        Number of nearest neighbours used to build the affinity graph.
    knn_max : int, optional
        Upper bound on the number of neighbours that the graph may use.
        If ``None`` it defaults to ``3 * knn``.
    t : int, optional (default=2)
        Diffusion time – how many times the diffusion operator is applied.
    n_pca : int, optional (default=50)
        Dimensionality of the PCA space used internally by ``graphtools``.
    decay : float, optional (default=1)
        Controls the exponential decay of the diffusion kernel.
    random_state : int or None, optional
        Random seed for the neighbour search.
    n_jobs : int, optional (default=2)
        Number of CPU cores used by the neighbour search.
    verbose : bool, optional (default=False)
        Print a few diagnostics.
    mix_alpha : float in [0,1], optional (default=0.5)
        Convex‑mixing weight between the original variance‑stabilised
        data and the fully diffused data.  ``0`` returns the raw
        variance‑stabilised matrix (no smoothing), ``1`` returns the
        pure diffusion result.
    use_anscombe : bool, optional (default=False)
        If ``True`` use the Anscombe variance‑stabilising transform
        ``y = 2*sqrt(x + 3/8)`` instead of the simple square‑root.  The
        inverse is ``x = (y/2)**2 - 3/8``.
    **kwargs
        Additional arguments are ignored (kept for compatibility).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised *raw* counts (still on the original count scale).
        The matrix can be fed directly to the provided ``evaluate_*`` functions.
    """
    # ------------------------------------------------------------------
    # Imports – kept inside the function so that the file has no side
    # effects and the solution works in the execution sandbox.
    # ------------------------------------------------------------------
    import numpy as np
    import graphtools
    import scprep
    import scipy.sparse as sp

    # ------------------------------------------------------------------
    # Extract / set hyper‑parameters
    # ------------------------------------------------------------------
    knn = kwargs.get("knn", 10)
    knn_max = kwargs.get("knn_max", None)
    t = kwargs.get("t", 2)
    n_pca = kwargs.get("n_pca", 50)
    decay = kwargs.get("decay", 1)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 2)
    verbose = kwargs.get("verbose", False)
    mix_alpha = kwargs.get("mix_alpha", 0.5)          # 0 ≤ mix_alpha ≤ 1
    use_anscombe = kwargs.get("use_anscombe", False)

    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 1)   Bring the data into a dense ``float64`` matrix and remember
    #      the original library sizes (total UMI count per cell).  These
    #      library sizes are only used *after* diffusion – exactly the
    #      “denoise‑first, normalise‑later” strategy.
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    libsize = X.sum(axis=1)                     # shape (n_cells,)
    libsize = np.where(libsize == 0, 1.0, libsize)   # guard against empty cells

    # ------------------------------------------------------------------
    # 2)   Variance‑stabilising transform.
    #      • Simple sqrt works well and keeps exact zeros.
    #      • The (optional) Anscombe transform is a more accurate VST for
    #        Poisson data but is a little more expensive.
    # ------------------------------------------------------------------
    if use_anscombe:
        # y = 2 * sqrt(x + 3/8)
        X_vs = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_vs = np.sqrt(X)                      # shape (n_cells, n_genes)

    # ------------------------------------------------------------------
    # 3)   Build the diffusion graph directly on the variance‑stabilised
    #      data *without* any library‑size normalisation (the key insight).
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_vs,
        n_pca=n_pca if X_vs.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-5,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )
    diff_op = graph.diff_op                     # (n_cells, n_cells) – row‑stochastic

    # ------------------------------------------------------------------
    # 4)   Diffuse the transformed matrix.
    #      We use an iterative multiplication which never materialises a
    #      dense power of ``diff_op``.
    # ------------------------------------------------------------------
    data = X_vs
    for _ in range(max(t, 1)):
        # ``diff_op`` may be sparse; ``dot`` works for both.
        data = diff_op.dot(data) if sp.issparse(diff_op) else diff_op @ data

    # ------------------------------------------------------------------
    # 5)   Optional convex mixing with the original (pre‑diffusion) matrix.
    #      This retains some of the high‑frequency signal and, for zero
    #      entries, guarantees even smaller post‑diffusion values.
    # ------------------------------------------------------------------
    if not (0.0 <= mix_alpha <= 1.0):
        raise ValueError("mix_alpha must be between 0 and 1")
    if mix_alpha != 1.0:
        data = (1.0 - mix_alpha) * X_vs + mix_alpha * data

    # ------------------------------------------------------------------
    # 6)   Inverse variance‑stabilising transform.
    # ------------------------------------------------------------------
    if use_anscombe:
        # inverse of y = 2*sqrt(x + 3/8) → x ≈ (y/2)^2 - 3/8
        denoised = (data / 2.0) ** 2 - 3.0 / 8.0
    else:
        denoised = np.square(data)             # (sqrt)⁻¹

    # Numerical noise can produce tiny negatives – clip to zero.
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 7)   Rescale each cell back to its original library size.
    #      This is the *second* normalisation step (after diffusion)
    #      and therefore respects the “reverse‑normalisation” rule.
    # ------------------------------------------------------------------
    cell_sum = denoised.sum(axis=1)
    cell_sum = np.where(cell_sum == 0, 1.0, cell_sum)   # avoid division by zero
    scaling = libsize / cell_sum                         # shape (n_cells,)
    denoised = denoised * scaling[:, None]

    if verbose:
        tot = denoised.sum()
        print(f"[magic_denoise] finished – total sum {tot:.3f}")

    return denoised
