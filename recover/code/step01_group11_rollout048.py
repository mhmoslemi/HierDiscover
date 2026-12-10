import numpy as np
import scprep
import graphtools
import warnings


def _anscombe_transform(x: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data."""
    return 2.0 * np.sqrt(x + 3.0 / 8.0)


def _anscombe_inverse(y: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform (clipped at zero)."""
    inv = (y / 2.0) ** 2 - 3.0 / 8.0
    inv[inv < 0.0] = 0.0
    return inv


def _sqrt_transform(x: np.ndarray) -> np.ndarray:
    return np.sqrt(x)


def _sqrt_inverse(y: np.ndarray) -> np.ndarray:
    return np.square(y)


def _select_hvg(matrix: np.ndarray, n_hvg: int | None) -> np.ndarray:
    """Return a boolean mask selecting the top‑`n_hvg` genes by variance‑over‑mean."""
    if n_hvg is None or n_hvg >= matrix.shape[1]:
        return np.ones(matrix.shape[1], dtype=bool)

    gene_means = np.mean(matrix, axis=0)
    gene_vars = np.var(matrix, axis=0)
    # avoid division by zero
    score = gene_vars / (gene_means + 1e-12)
    # pick top‑n_hvg
    top_idx = np.argpartition(-score, n_hvg)[:n_hvg]
    mask = np.zeros(matrix.shape[1], dtype=bool)
    mask[top_idx] = True
    return mask


def magic_denoise(
    X,
    # diffusion hyper‑parameters
    knn: int = 15,
    t: int = 2,
    n_pca: int | None = 30,
    solver: str = "exact",           # kept for API compatibility – not used internally
    decay: float = 1.0,
    knn_max: int | None = None,
    # random seed / parallelism
    random_state: int | None = None,
    n_jobs: int = 2,
    # additional tricks
    n_hvg: int | None = 2000,        # number of highly‑variable genes for graph building
    transform: str = "anscombe",     # "sqrt" or "anscombe"
    gene_scaling: bool = True,
    scaling_method: str = "median",  # "mean" or "median"
    eps: float = 0.0,                # tiny constant added before inverse transform
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC‑style) pipeline
    that incorporates a variance‑stabilising Anscombe transform, median gene‑wise
    scaling, and a HVG‑based affinity graph. The implementation respects the
    original API and runs comfortably within the 400 s time budget.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Same meaning as in the original MAGIC implementation.

    n_hvg : int or None, default 2000
        Number of highly‑variable genes used to construct the k‑NN graph.
        If ``None`` or larger than the gene count, all genes are used.

    transform : {"sqrt", "anscombe"}, default "anscombe"
        Variance‑stabilising transform applied before normalisation.

    gene_scaling : bool, default True
        Whether to scale each gene to unit central tendency (mean/median).

    scaling_method : {"mean", "median"}, default "median"
        Central tendency used for gene‑wise scaling.

    eps : float, default 0.0
        Small constant added before the inverse transform (prevents exact zeros).

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) counts, same shape as the input.
    """
    # ----------------------------------------------------------------------
    # 0) Basic handling and imports
    # ----------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] start")

    # Convert to a dense float64 array (scprep handles sparse inputs)
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ----------------------------------------------------------------------
    # 1) Variance‑stabilising transform (sqrt or Anscombe)
    # ----------------------------------------------------------------------
    if transform == "anscombe":
        if verbose:
            print("[magic_denoise] applying Anscombe transform")
        X_trans = _anscombe_transform(X_arr)
        inverse_transform = _anscombe_inverse
    else:
        if verbose:
            print("[magic_denoise] applying sqrt transform")
        X_trans = _sqrt_transform(X_arr)
        inverse_transform = _sqrt_inverse

    # ----------------------------------------------------------------------
    # 2) Library‑size normalisation (row‑sums → 1)
    # ----------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] library‑size normalisation (row‑sums → 1)")
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )   # X_norm has row‑sums = 1, libsize = original row‑sums

    # ----------------------------------------------------------------------
    # 3) Optional gene‑wise scaling (unit mean/median)
    # ----------------------------------------------------------------------
    if gene_scaling:
        if scaling_method == "mean":
            gene_center = np.mean(X_norm, axis=0)
        else:
            gene_center = np.median(X_norm, axis=0)

        # Guard against zero‑centred genes
        gene_center[gene_center == 0] = 1.0
        X_scaled = X_norm / gene_center
        if verbose:
            print(f"[magic_denoise] gene‑wise scaling applied ({scaling_method})")
    else:
        gene_center = None
        X_scaled = X_norm

    # ----------------------------------------------------------------------
    # 4) Build a k‑NN diffusion graph on a HVG sub‑space
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Select HVGs *after* the library‑size normalisation & (optional) scaling
    hvg_mask = _select_hvg(X_scaled, n_hvg)
    X_basis = X_scaled[:, hvg_mask]

    if verbose:
        print(f"[magic_denoise] building graph on {X_basis.shape[1]} HVG features "
              f"(knn={knn}, n_pca={n_pca})")

    graph = graphtools.Graph(
        X_basis,
        n_pca=n_pca if (n_pca is not None and X_basis.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                 # (n_cells, n_cells) row‑stochastic matrix

    # ----------------------------------------------------------------------
    # 5) Diffuse the *full* scaled matrix using the HVG‑derived operator
    # ----------------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] diffusing for t={t} steps")
    data_imputed = X_scaled.copy()
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print(f"  diffusion step {step + 1}/{t} – sum={data_imputed.sum():.6f}")

    # ----------------------------------------------------------------------
    # 6) Undo gene‑wise scaling
    # ----------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] reverting gene scaling")
        data_imputed = data_imputed * gene_center

    # ----------------------------------------------------------------------
    # 7) Inverse variance‑stabilising transform (square or Anscombe inverse)
    # ----------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] applying inverse variance‑stabilising transform")
    if eps != 0.0:
        data_imputed = inverse_transform(data_imputed + eps)
    else:
        data_imputed = inverse_transform(data_imputed)

    # ----------------------------------------------------------------------
    # 8) Restore original library sizes
    # ----------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] re‑applying original library sizes")
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # ----------------------------------------------------------------------
    # 9) Final safety checks – non‑negative, finite numbers only
    # ----------------------------------------------------------------------
    denoised = np.maximum(denoised, 0.0)
    denoised = np.nan_to_num(denoised, nan=0.0, posinf=0.0, neginf=0.0)

    if verbose:
        print("[magic_denoise] finished – shape:", denoised.shape)

    return denoised
