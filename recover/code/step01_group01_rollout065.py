import numpy as np
import graphtools
import scprep
import warnings


def _anscombe_transform(X, offset=3.0 / 8.0):
    """Anscombe variance‑stabilising transform:  y = 2*sqrt(x + 3/8)."""
    return 2.0 * np.sqrt(X + offset)


def _inverse_anscombe(Y, offset=3.0 / 8.0):
    """Inverse of the Anscombe transform:  x̂ = (y/2)² – 3/8."""
    return (Y / 2.0) ** 2 - offset


def _diffuse_data(graph, data, t, solver="approximate", verbose=False):
    """Diffuses `data` on the graph `t` times.
    Works with both dense and sparse diffusion operators.
    """
    if t <= 0:
        return data

    diff_op = graph.diff_op

    # Use a dense matrix power when feasible (small cell numbers)
    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix power for diffusion (t={})".format(t))
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print("[magic_denoise] iterative diffusion (t={})".format(t))
        result = data
        for _ in range(t):
            result = diff_op @ result
        return result


def magic_denoise(
    X,
    knn=20,
    t=3,
    n_pca=30,
    solver="approximate",
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    mix_alpha=0.0,
    small_threshold=0.5,
    anscombe_offset=3.0 / 8.0,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count data with a diffusion‑based (MAGIC) pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 20
        Number of neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps (graph power).
    n_pca : int, default 30
        Dimensionality of the PCA reduction performed internally by
        ``graphtools.Graph``.
    solver : {{'approximate', 'exact'}}, default 'approximate'
        Whether to use the low‑rank approximation (faster) or the exact
        diffusion operator.
    decay : float, default 1.0
        Decay factor for the Gaussian kernel inside the graph.
    knn_max : int or None, default None (`knn*3` is used)
        Upper bound on neighbours before the decay is applied.
    random_state : int or ``np.random.RandomState`` or None, default None
        Seed for reproducible neighbour selection.
    n_jobs : int, default 1
        Number of threads used by ``graphtools`` (if the underlying
        implementation respects it).
    verbose : bool, default False
        Print progress information.
    mix_alpha : float in [0, 1], default 0.0
        Weight of the original raw counts in the final output:
        ``final = (1‑mix_alpha)·denoised + mix_alpha·raw``.
        Keeping this at 0 removes raw noise and usually lowers MSE.
    small_threshold : float, default 0.5
        Values lower than this after the inverse‑transform are set exactly
        to zero – this removes spurious tiny signals that would otherwise
        increase the Poisson loss.
    anscombe_offset : float, default 3/8
        Offset used in the Anscombe transform; the default is the classic
        variance‑stabilising constant for Poisson data.
    **kwargs
        Ignored – retained for backward compatibility.

    Returns
    -------
    denoised_X : numpy.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (floating point).  The shape matches the
        input matrix.
    """
    # ------------------------------------------------------------------ #
    # 1) Convert input to a dense float64 array
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------ #
    # 2) Variance‑stabilising Anscombe transform
    # ------------------------------------------------------------------ #
    X_ans = _anscombe_transform(X_arr, offset=anscombe_offset)   # (cells, genes)

    # ------------------------------------------------------------------ #
    # 3) Library‑size normalisation (rows sum to 1)
    # ------------------------------------------------------------------ #
    libsize_ans = X_ans.sum(axis=1)                # total transformed signal per cell
    # protect against division by zero (empty cells)
    libsize_safe = np.where(libsize_ans > 0, libsize_ans, 1.0)
    X_norm = X_ans / libsize_safe[:, None]        # each row now has sum = 1

    # ------------------------------------------------------------------ #
    # 4) Build the affinity graph (core of MAGIC)
    # ------------------------------------------------------------------ #
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    # Choose the data matrix that the diffusion operator expects
    if solver == "approximate":
        data_for_diff = graph.data_nu
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------ #
    # 5) Diffuse the data
    # ------------------------------------------------------------------ #
    diffused = _diffuse_data(
        graph,
        data_for_diff,
        t=t,
        solver=solver,
        verbose=verbose,
    )

    # If the approximate solver was used we must undo its internal whitening
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------ #
    # 6) Undo the Anscombe transform
    # ------------------------------------------------------------------ #
    # First bring the data back to the original transformed scale
    diffused_transformed = diffused * libsize_ans[:, None]          # undo row‑normalisation
    # Inverse Anscombe (may produce tiny negatives)
    diffused_counts = _inverse_anscombe(diffused_transformed, offset=anscombe_offset)

    # Clip any negative values that arise from the subtraction of the offset
    diffused_counts = np.maximum(diffused_counts, 0.0)

    # ------------------------------------------------------------------ #
    # 7) Rescale each cell to its original total UMI count (raw library size)
    # ------------------------------------------------------------------ #
    raw_libsize = X_arr.sum(axis=1)                # shape (cells,)
    row_sums = diffused_counts.sum(axis=1)
    # Avoid division by zero for empty rows
    scaling_factors = np.where(row_sums > 0, raw_libsize / row_sums, 0.0)
    diffused_counts = diffused_counts * scaling_factors[:, None]

    # ------------------------------------------------------------------ #
    # 8) Optional mixing with the raw matrix (bias‑variance trade‑off)
    # ------------------------------------------------------------------ #
    if mix_alpha > 0.0:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        diffused_counts = (1.0 - mix_alpha) * diffused_counts + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 9) Hard‑threshold very small values (remove spurious noise)
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        diffused_counts[diffused_counts < small_threshold] = 0.0

    # ------------------------------------------------------------------ #
    # 10) Final sanity checks & return
    # ------------------------------------------------------------------ #
    denoised_X = np.maximum(diffused_counts, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
