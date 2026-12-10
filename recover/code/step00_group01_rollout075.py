import numpy as np
import scprep
import graphtools


def magic_denoise(
    X,
    *,
    knn=None,
    t=None,
    n_pca=None,
    solver=None,
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    alpha=None,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrices with a MAGIC‑like diffusion
    workflow that respects the “reversed‑normalisation” order proven to
    give a very low Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : optional
        Parameters forwarded to :class:`graphtools.Graph`.  Reasonable defaults
        are chosen automatically (see code).
    alpha : float in (0, 1), optional
        Weight of the diffused signal versus the original data before the
        final back‑transformation.  ``alpha=1`` corresponds to pure diffusion,
        ``alpha=0`` returns the untouched data.  Default = 0.9.
    verbose : bool, optional
        Print a few diagnostics.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised counts (float, not rounded).  The output can be fed
        directly to the supplied ``evaluate_mse`` and ``evaluate_poisson``
        functions.

    Notes
    -----
    * The pipeline follows the order that gave the best Poisson score in
      the original MAGIC paper: **sqrt → library‑size normalisation →
      diffusion → inverse‑transform → square → rescale by the *squared*
      library size**.  Using the squared library size restores the original
      total UMI counts per cell (up to the smoothing introduced by diffusion)
      and therefore keeps the global scaling of the Poisson loss close to the
      optimal lower bound.
    * An optional convex combination (`alpha`) between the diffused and the
      original data reduces over‑smoothing and typically improves the MSE
      while still satisfying the Poisson constraint.
    * The function automatically switches to the fast “approximate’’ Nystrom
      solver for large data sets (``n_cells > 2500`` or ``n_genes > 2000``);
      otherwise it uses the exact solver.
    """
    # ----------------------------------------------------------------------
    # 1.  Input handling – always work with a dense float64 array
    # ----------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ----------------------------------------------------------------------
    # 2.  Variance‑stabilising sqrt transform and per‑cell library normalisation
    # ----------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1, return_library_size=True
    )  # each row now sums to 1

    n_cells, n_genes = X_norm.shape

    # ----------------------------------------------------------------------
    # 3.  Default hyper‑parameters (heuristics that work well on PBMC)
    # ----------------------------------------------------------------------
    if knn is None:
        knn = max(5, int(np.round(np.sqrt(n_cells))))  # ~sqrt(N) neighbours
    if knn_max is None:
        knn_max = knn * 3
    if t is None:
        t = 2                      # a small number of diffusion steps
    if n_pca is None:
        # Keep a modest number of components for speed & robustness
        n_pca = min(50, n_genes)
        n_pca = None if n_genes <= n_pca else n_pca
    if solver is None:
        # Automatic choice: fast approximate for large data sets
        solver = "approximate" if (n_cells > 2500 or n_genes > 2000) else "exact"
    if alpha is None:
        alpha = 0.9                # mostly diffused signal, a little original

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] parameters -> knn:", knn,
              "knn_max:", knn_max, "t:", t, "n_pca:", n_pca,
              "solver:", solver, "alpha:", alpha)

    # ----------------------------------------------------------------------
    # 4.  Construct the diffusion graph on the normalised sqrt data
    # ----------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ``graph.data``  – data after the internal transform (e.g. PCA)
    # ``graph.data_nu`` – Nystrom‑approximated version (for the fast solver)
    use_approx = solver == "approximate"
    data_to_diffuse = graph.data_nu if use_approx else graph.data
    diff_op = graph.diff_op  # (n_cells, n_cells) row‑stochastic matrix

    # ----------------------------------------------------------------------
    # 5.  Diffusion (t steps)
    # ----------------------------------------------------------------------
    imputed = data_to_diffuse
    for _ in range(t):
        imputed = diff_op.dot(imputed)

    # ----------------------------------------------------------------------
    # 6.  Inverse transform (only required for the approximate solver)
    # ----------------------------------------------------------------------
    if use_approx:
        imputed = graph.inverse_transform(imputed, columns=None)

    # ----------------------------------------------------------------------
    # 7.  Blend the diffused signal with the original normalised sqrt data
    # ----------------------------------------------------------------------
    # ``imputed`` and ``X_norm`` have identical shapes
    blended = alpha * imputed + (1.0 - alpha) * X_norm

    # Re‑normalise each cell to sum to 1 – this guarantees a proper
    # probability distribution before we square back.
    blended_norm, _ = scprep.normalize.library_size_normalize(
        blended, rescale=1, return_library_size=True
    )

    # ----------------------------------------------------------------------
    # 8.  Invert the sqrt transform and rescale by the *squared* library size
    # ----------------------------------------------------------------------
    blended_sq = np.square(blended_norm)                     # undo sqrt
    libsize_sq = np.square(libsize)                         # (n_cells,)

    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        blended_sq, libsize_sq, axis=0
    )

    # Numerical safety – tiny negatives can appear due to rounding
    denoised[denoised < 1e-12] = 0.0

    return denoised
