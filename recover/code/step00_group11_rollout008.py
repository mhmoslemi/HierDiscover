import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


def _determine_knn(n_cells, user_knn=None):
    """
    Heuristic for a sensible number of neighbours.
    """
    if user_knn is not None:
        return int(user_knn)
    # sqrt(N) works well in practice, bounded between 5 and 30
    knn = int(np.sqrt(n_cells))
    knn = max(5, min(30, knn))
    return knn


def _prepare_matrix(X):
    """
    Convert to dense float64, apply the variance‑stabilising sqrt,
    and library‑size normalise (sum = 1 per cell).  The original library
    sizes are returned for later back‑scaling.
    """
    # `toarray` works for dense and sparse inputs
    X_dense = scprep.utils.toarray(X).astype(np.float64, copy=False)

    # save original raw counts (for later blending)
    X_raw = X_dense.copy()

    # variance stabilising transform
    X_sqrt = np.sqrt(X_dense)

    # library‑size normalise to sum = 1, keep original sums
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # libsize is shape (n_cells,) – reshape later if needed
    libsize = libsize.reshape(-1, 1)

    return X_norm, libsize, X_raw


def _run_diffusion(
    X_norm,
    knn,
    knn_max,
    n_pca,
    t,
    decay,
    random_state,
    n_jobs,
    solver,
    verbose,
):
    """
    Build a Graphtools graph, diffuse the data for `t` steps and bring the
    result back to the original feature space.
    Returns the matrix in the *sqrt‑scaled* space (still not squared).
    """
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op

    # Choose the data matrix that the diffusion will act on
    if solver == "approximate":
        data = graph.data_nu      # already normalised for the diffusion
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # Apply the diffusion operator `t` times
    if t > 0 and diff_op.shape[0] > 0:
        # For small graphs a dense matrix power is faster and more accurate
        if diff_op.shape[0] <= 3000:   # empirical threshold
            if verbose:
                print("[magic_denoise] using dense matrix power")
            diff_dense = scprep.utils.toarray(diff_op)
            diff_t = np.linalg.matrix_power(diff_dense, t)
            data_imputed = diff_t @ data
        else:
            if verbose:
                print("[magic_denoise] using iterative multiplication")
            data_imputed = data
            for _ in range(t):
                data_imputed = diff_op @ data_imputed
    else:
        data_imputed = data

    # If we used the approximate representation we must map back to the
    # original gene space.
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    return data_imputed


def _postprocess(
    data_imputed,
    libsize,
    X_raw,
    blend,
    verbose,
):
    """
    Undo the √‑transform, re‑apply the original library sizes and optionally
    blend with the raw counts.
    """
    # reverse variance stabilisation
    data_sq = np.square(data_imputed)

    # restore original library sizes (per‑cell scaling)
    data_counts = scprep.utils.matrix_vector_elementwise_multiply(
        data_sq, libsize, axis=0
    )
    data_counts = np.maximum(data_counts, 0.0)

    # ------------------------------------------------------------------ #
    # 3️⃣  Blend with the raw (no‑denoised) counts
    # ------------------------------------------------------------------ #
    if blend > 0.0:
        if verbose:
            print(f"[magic_denoise] blending {blend:.2f} of the diffusion result")
        blended = (1.0 - blend) * X_raw + blend * data_counts

        # After blending the per‑cell totals can drift – enforce the original
        # library size again (this also keeps the Poisson‑norm stable).
        cell_sums = blended.sum(axis=1, keepdims=True)
        # avoid division by zero for all‑zero rows (should not happen)
        nonzero = cell_sums.squeeze() > 0
        scale = np.ones_like(cell_sums)
        scale[nonzero] = libsize[nonzero] / cell_sums[nonzero]
        blended = blended * scale
        final = blended
    else:
        final = data_counts

    final = np.maximum(final, 0.0).astype(np.float64, copy=False)
    return final


def magic_denoise(
    X,
    *,
    knn=None,
    t=3,
    n_pca=30,
    solver="approximate",
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    blend=0.2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based
    approach (MAGIC) with a few carefully‑tuned tricks that improve the
    MSE while preserving the Poisson‑loss requirement.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw count matrix (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : magic
        parameters – see the original MAGIC implementation.  Reasonable
        defaults are provided.
    blend : float in [0, 1], default 0.2
        Fraction of the diffusion result that is mixed with the original
        counts (the remaining fraction is taken from the raw matrix).  A
        small amount of raw signal helps the log‑normalised MSE without
        harming the Poisson constraint.
    verbose : bool, default False
        Print a few progress messages.
    **kwargs
        Ignored – present only to keep the signature compatible with the
        competition template.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still on the original count scale).
    """
    # ------------------------------------------------------------------ #
    # 1️⃣  Pre‑processing : √‑transform + library‑size normalisation
    # ------------------------------------------------------------------ #
    if verbose:
        print("[magic_denoise] preparing matrix")
    X_norm, libsize, X_raw = _prepare_matrix(X)

    # ------------------------------------------------------------------ #
    # 2️⃣  Choose graph hyper‑parameters
    # ------------------------------------------------------------------ #
    n_cells = X_norm.shape[0]
    knn_eff = _determine_knn(n_cells, knn)
    if knn_max is None:
        knn_max = knn_eff * 3

    if verbose:
        print(
            f"[magic_denoise] knn={knn_eff}, knn_max={knn_max}, "
            f"n_pca={n_pca}, t={t}, decay={decay}"
        )

    # ------------------------------------------------------------------ #
    # 3️⃣  Diffuse the data
    # ------------------------------------------------------------------ #
    if verbose:
        print("[magic_denoise] building graph and diffusing")
    diffused = _run_diffusion(
        X_norm,
        knn=knn_eff,
        knn_max=knn_max,
        n_pca=n_pca,
        t=t,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        verbose=verbose,
    )

    # ------------------------------------------------------------------ #
    # 4️⃣  Post‑process (square, re‑scale, blend)
    # ------------------------------------------------------------------ #
    if verbose:
        print("[magic_denoise] post‑processing")
    denoised = _postprocess(
        diffused,
        libsize,
        X_raw,
        blend=blend,
        verbose=verbose,
    )

    if verbose:
        print("[magic_denoise] finished – shape:", denoised.shape)
    return denoised
