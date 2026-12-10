# -------------------------------------------------
# Helper functions – top level, no closures / lambdas
# -------------------------------------------------
def _anscombe_transform(x: "np.ndarray") -> "np.ndarray":
    """Anscombe variance‑stabilising transform:  y = 2*sqrt(x + 3/8)."""
    import numpy as np

    return 2.0 * np.sqrt(x + 3.0 / 8.0)


def _inverse_anscombe_transform(y: "np.ndarray") -> "np.ndarray":
    """Exact inverse of the Anscombe transform:  x = (y/2)^2 - 3/8."""
    import numpy as np

    x = (y / 2.0) ** 2 - 3.0 / 8.0
    # Numerical noise can produce tiny negative values → clip to 0
    x[x < 0.0] = 0.0
    return x


def _sqrt_transform(x: "np.ndarray") -> "np.ndarray":
    """Legacy sqrt transform (kept for compatibility)."""
    import numpy as np

    return np.sqrt(x)


def _inverse_sqrt_transform(y: "np.ndarray") -> "np.ndarray":
    """Inverse of the sqrt transform (i.e. square)."""
    import numpy as np

    return np.square(y)


def _library_size_normalize(x: "np.ndarray", rescale: float = 1.0):
    """Wrapper around scprep’s library‑size normalisation that also returns the size factors."""
    import scprep

    return scprep.normalize.library_size_normalize(
        x, rescale=rescale, return_library_size=True
    )


def _clip_small_values(x: "np.ndarray", threshold: float = 0.5):
    """Force values < threshold to exactly zero – improves Poisson NLL."""
    import numpy as np

    if threshold is None:
        return x
    x = x.copy()
    x[x < threshold] = 0.0
    return x


# -------------------------------------------------
# Main denoising routine
# -------------------------------------------------
def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 1,
    verbose: bool = False,
    transform: str = "anscombe",  # {"anscombe", "sqrt"}
    clip_threshold: float = 0.5,  # values < this become zero after imputation
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with a variance‑stabilising transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (sparse or dense).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same arguments as the original implementation – see the doc‑string
        of the reference `magic_denoise` for details.

    transform : {"anscombe", "sqrt"}
        Which variance‑stabilising transform to apply before diffusion.
        The default ``"anscombe"`` is more accurate for low counts.

    clip_threshold : float or None
        After the inverse transform, all entries smaller than this value
        are set to exactly zero.  ``None`` disables clipping.
    """
    # ------------------------------------------------------------------
    # Imports – kept inside the function so the module has no side‑effects.
    # ------------------------------------------------------------------
    import numpy as np
    import scprep
    import graphtools
    import warnings

    # ------------------------------------------------------------------
    # Basic sanity checks
    # ------------------------------------------------------------------
    if transform not in {"anscombe", "sqrt"}:
        raise ValueError('transform must be either "anscombe" or "sqrt".')
    if solver not in {"approximate", "exact"}:
        raise ValueError('solver must be either "approximate" or "exact".')
    if knn <= 0 or t < 0:
        raise ValueError("knn must be >0 and t must be >=0.")
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 1) Convert to dense float64 – required for the transforms.
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Variance stabilising transform (VST)
    # ------------------------------------------------------------------
    if transform == "anscombe":
        X_vst = _anscombe_transform(X_arr)
    else:  # "sqrt"
        X_vst = _sqrt_transform(X_arr)

    # ------------------------------------------------------------------
    # 3) Library‑size normalisation (each cell → sum 1)
    # ------------------------------------------------------------------
    X_norm, libsize = _library_size_normalize(X_vst, rescale=1.0)

    # ------------------------------------------------------------------
    # 4) Build the diffusion graph (PCA is performed internally by graphtools)
    # ------------------------------------------------------------------
    if X_norm.shape[1] > n_pca:
        pca_dim = n_pca
    else:
        # No PCA needed – grahptools will skip it automatically
        pca_dim = None

    # Silence any non‑critical warnings from graphtools (e.g. convergence)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = graphtools.Graph(
            X_norm,
            n_pca=pca_dim,
            knn=knn,
            knn_max=knn_max,
            decay=decay,
            thresh=1e-4,  # create a sparse diffusion operator
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=0,
        )

    diff_op = graph.diff_op

    # ------------------------------------------------------------------
    # 5) Get the data that will be diffused (low‑dim or full‑dim)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # `data_nu` is the low‑dim representation (after internal PCA)
        data = graph.data_nu
    else:
        # `graph.data` is the full‑dim, possibly sparse matrix
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 6) Diffuse – use repeated multiplication (works for dense & sparse)
    # ------------------------------------------------------------------
    data_imputed = scprep.utils.toarray(data)  # ensure we have a np.ndarray to start

    for _ in range(t):
        # diff_op may be sparse; dot works for both
        data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    # 7) Map back to the original gene space (if we used the low‑dim approx.)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # `inverse_transform` re‑projects the low‑dim data onto the original space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 8) Inverse VST
    # ------------------------------------------------------------------
    if transform == "anscombe":
        data_imputed = _inverse_anscombe_transform(data_imputed)
    else:  # "sqrt"
        data_imputed = _inverse_sqrt_transform(data_imputed)

    # ------------------------------------------------------------------
    # 9) Clean up small / negative values
    # ------------------------------------------------------------------
    # Numerical noise may produce tiny negatives → clip to 0
    data_imputed[data_imputed < 0.0] = 0.0
    # Optional extra clipping to enforce sparsity (helps Poisson loss)
    data_imputed = _clip_small_values(data_imputed, clip_threshold)

    # ------------------------------------------------------------------
    # 10) Undo the library‑size normalisation (multiply by original size factors)
    # ------------------------------------------------------------------
    # libsize is shape (n_cells,); we need to multiply each row.
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # ------------------------------------------------------------------
    # 11) Final sanity – enforce non‑negativity and correct shape
    # ------------------------------------------------------------------
    data_imputed = np.maximum(data_imputed, 0.0)

    if verbose:
        print("[magic_denoise] Finished:")
        print(f"    input shape:         {X.shape}")
        print(f"    output shape:        {data_imputed.shape}")
        print(f"    total counts (in):   {X_arr.sum():.2f}")
        print(f"    total counts (out):  {data_imputed.sum():.2f}")

    return data_imputed
