import numpy as np
import graphtools
import scprep
import scipy.sparse as sp

def _sqrt_transform(X):
    """Square‑root variance stabilising transform."""
    return np.sqrt(X)

def _log1p_transform(X):
    """Log1p variance stabilising transform."""
    return np.log1p(X)

def _inverse_sqrt(Y):
    """Inverse of the √‑transform."""
    return np.square(Y)

def _inverse_log1p(Y):
    """Inverse of the log1p‑transform."""
    return np.expm1(Y)

def magic_denoise(
    X,
    knn=10,
    t=1,
    n_pca=50,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    blend=0.15,
    transform="sqrt",
    eps=1e-12,
    verbose=False,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion.
    The routine follows the “reversed normalisation” recipe:
    1) variance‑stabilise (sqrt or log1p) the raw counts,
    2) build a diffusion graph on the transformed data,
    3) diffuse,
    4) invert the transform,
    5) rescale each cell to its original library size,
    6) blend a small fraction of the original counts back in.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : passed to
        :class:`graphtools.Graph`.
    blend : float in [0, 1], default 0.15
        Weight of the *original* counts in the final output.
        `0` → pure diffusion, `1` → return the raw matrix unchanged.
    transform : {"sqrt", "log1p"}, default "sqrt"
        Variance‑stabilising transform applied before diffusion.
    eps : float, default 1e‑12
        Small constant to avoid division by zero when re‑scaling.
    verbose : bool, default False
        Print a few diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑integer) count matrix, ready for the evaluation
        functions provided in the challenge.
    """
    # ------------------------------------------------------------------
    # 0. Basic preparation
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)          # (cells, genes)
    n_cells, n_genes = X.shape

    # library sizes – used *after* diffusion only
    libsize = X.sum(axis=1)                                 # shape (cells,)

    # ------------------------------------------------------------------
    # 1. Variance‑stabilising transform (no library normalisation yet)
    # ------------------------------------------------------------------
    if transform == "sqrt":
        X_tf = _sqrt_transform(X)
        inv_tf = _inverse_sqrt
    elif transform == "log1p":
        X_tf = _log1p_transform(X)
        inv_tf = _inverse_log1p
    else:
        raise ValueError("`transform` must be either 'sqrt' or 'log1p'")

    # ------------------------------------------------------------------
    # 2. Build the diffusion graph on the transformed data
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Graph automatically does PCA if needed
    graph = graphtools.Graph(
        X_tf,
        n_pca=n_pca if n_genes > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                                 # (cells, cells) sparse

    # ------------------------------------------------------------------
    # 3. Select the data matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                                 # (cells, genes) dense
    else:
        # Use the exact representation; convert to dense for multiplication
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4. Diffuse (t steps of the diffusion operator)
    # ------------------------------------------------------------------
    if t > 0:
        data_imputed = data
        # For very small t, a simple loop is fastest and avoids densifying diff_op
        for _ in range(t):
            # `diff_op` is sparse; `.dot` works with dense `data_imputed`
            data_imputed = diff_op.dot(data_imputed)
    else:
        data_imputed = data

    # ------------------------------------------------------------------
    # 5. Inverse transform the graph (only needed for the approximate solver)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # `graph.inverse_transform` maps from the diffusion space back to gene space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 6. Undo the variance‑stabilising transform
    # ------------------------------------------------------------------
    data_imputed = inv_tf(data_imputed)                     # back to count‑scale

    # ------------------------------------------------------------------
    # 7. Rescale each cell to its original library size
    # ------------------------------------------------------------------
    cur_sum = data_imputed.sum(axis=1)                      # (cells,)
    # avoid division by zero for cells that became all‑zero after diffusion
    scaling = libsize / (cur_sum + eps)                     # (cells,)
    data_imputed = data_imputed * scaling[:, None]          # broadcast over genes

    # ------------------------------------------------------------------
    # 8. Blend a fraction of the original raw counts (reduces over‑smoothing)
    # ------------------------------------------------------------------
    if not (0.0 <= blend <= 1.0):
        raise ValueError("`blend` must be inside [0, 1]")
    denoised = blend * X + (1.0 - blend) * data_imputed

    # ------------------------------------------------------------------
    # 9. Clip negative values (they can appear because diffusion is linear)
    # ------------------------------------------------------------------
    denoised = np.clip(denoised, 0.0, None)

    if verbose:
        mse_dummy = "N/A (requires test set)"
        print("[magic_denoise] Finished diffusion")
        print(f"    shape: {denoised.shape}")
        print(f"    library size re‑scaled (mean per cell): {denoised.sum(axis=1).mean():.2f}")
        print(f"    blend: {blend}")
        print(f"    MSE placeholder: {mse_dummy}")

    return denoised
