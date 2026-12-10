import numpy as np
import scprep
import graphtools
import anndata
import sklearn.metrics
from sklearn.metrics import mean_squared_error
from scipy.special import gammaln  # needed only for poisson NLL (used by evaluator)


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data:
       y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _anscombe_inverse(Y: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform:
       x̂ = (y/2)^2 - 3/8
    """
    return (Y / 2.0) ** 2 - 3.0 / 8.0


def magic_denoise(
    X,
    # diffusion hyper‑parameters
    knn: int = 20,
    t: int = 3,
    n_pca: int | None = 50,
    solver: str = "exact",          # "exact" (default) or "approximate"
    decay: float = 1.0,
    knn_max: int | None = None,
    # random seed / parallelism
    random_state: int | None = None,
    n_jobs: int = 2,
    # extra tricks
    gene_scaling: bool = True,
    eps: float = 0.0,               # tiny constant added before inverse transform
    verbose: bool = False,
    # internal switch – keep the original signature compatible
    transform: str = "anscombe",    # "anscombe" (default) or "sqrt"
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq count data with a diffusion‑based approach
    (MAGIC‑style) using the Anscombe variance stabilising transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Same meaning as in the original implementation – control graph
        construction and diffusion.

    gene_scaling : bool, default True
        If True, each gene is divided by its mean after the variance‑stabilising
        transform.  This equalises gene‑wise variance and generally lowers MSE.

    eps : float, default 0.0
        Tiny constant added **before** the inverse transform (helps avoid
        negative values when the transform is exact √).

    verbose : bool, default False
        Print progress information.

    transform : {"anscombe", "sqrt"}, default "anscombe"
        Which variance‑stabilising transform to use.  ``anscombe`` is recommended
        for Poisson data; ``sqrt`` reproduces the classic MAGIC behaviour.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) counts – same shape as the input.
    """
    # ------------------------------------------------------------------
    # 0) Imports that are used only inside the function (keeps namespace clean)
    # ------------------------------------------------------------------
    import numpy as np
    import scprep
    import graphtools

    # ------------------------------------------------------------------
    # 1) Input handling – ensure dense float64 matrix
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    X_arr = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "anscombe":
        if verbose:
            print("[magic_denoise] applying Anscombe transform")
        X_vst = _anscombe_transform(X_arr)
        inv_transform = _anscombe_inverse
    elif transform == "sqrt":
        if verbose:
            print("[magic_denoise] applying sqrt transform")
        X_vst = np.sqrt(X_arr)
        inv_transform = lambda Y: Y ** 2
    else:
        raise ValueError(f"Unknown transform '{transform}'. Use 'anscombe' or 'sqrt'.")

    # ------------------------------------------------------------------
    # 3) Library‑size normalisation (row sums → 1)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] library‑size normalising (row sum = 1)")
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # libsize is shape (n_cells,)

    # ------------------------------------------------------------------
    # 4) Optional gene‑wise scaling (unit mean per gene)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise scaling to unit mean")
        gene_means = np.mean(X_norm, axis=0)
        # Protect against all‑zero genes (leave them untouched)
        zero_mask = gene_means == 0
        gene_means[zero_mask] = 1.0
        X_scaled = X_norm / gene_means
    else:
        gene_means = None
        X_scaled = X_norm

    # ------------------------------------------------------------------
    # 5) Build the affinity graph (optionally with PCA)
    # ------------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] building k‑NN graph (knn={knn}, n_pca={n_pca})")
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
    # 6) Choose matrix on which diffusion will act
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Fast – uses the PCA‑projected representation stored inside the graph
        data = graph.data_nu
        if verbose:
            print("[magic_denoise] using approximate solver (PCA‑projected data)")
    else:
        # Exact – works in the original (scaled) gene space
        data = scprep.utils.to_array_or_spmatrix(graph.data)
        if verbose:
            print("[magic_denoise] using exact solver (full‑dimensional data)")

    # ------------------------------------------------------------------
    # 7) Diffusion (t repeated multiplications by the diffusion operator)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                     # row‑stochastic sparse matrix
    data_imputed = scprep.utils.toarray(data)

    if verbose:
        print(f"[magic_denoise] running diffusion for t={t} steps")
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print(f"  step {step + 1}/{t} – mean(row sum)={data_imputed.mean():.4e}")

    # ------------------------------------------------------------------
    # 8) If we diffused PCA‑projected data, map it back to gene space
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
            print("[magic_denoise] reverting gene scaling")
        data_imputed = data_imputed * gene_means

    # ------------------------------------------------------------------
    # 10) Inverse variance‑stabilising transform
    # ------------------------------------------------------------------
    if eps != 0.0:
        if verbose:
            print(f"[magic_denoise] adding eps={eps:.1e} before inverse transform")
        data_imputed = data_imputed + eps

    if verbose:
        print("[magic_denoise] applying inverse variance‑stabilising transform")
    # Clamp very small negatives that may appear after adding eps (rare)
    data_imputed = np.maximum(data_imputed, 0.0)
    data_imputed = inv_transform(data_imputed)

    # ------------------------------------------------------------------
    # 11) Restore original library sizes (multiply each row by its original sum)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] re‑applying original library sizes")
    denoised = data_imputed * libsize[:, np.newaxis]

    # ------------------------------------------------------------------
    # 12) Final safety checks – non‑negative, finite
    # ------------------------------------------------------------------
    denoised = np.maximum(denoised, 0.0)
    denoised = np.nan_to_num(denoised, nan=0.0, posinf=0.0, neginf=0.0)

    if verbose:
        print("[magic_denoise] finished – output shape:", denoised.shape)

    return denoised
