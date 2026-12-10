import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings

def _default_knn(n_cells):
    return max(5, int(np.sqrt(n_cells)))

def _choose_solver(n_cells, max_exact=3000):
    return "exact" if n_cells <= max_exact else "approximate"

def magic_denoise(
    X,
    knn=None,
    t=3,
    n_pca=50,
    solver=None,
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    verbose=False,
    blend_raw=False,
    blend_alpha=0.5,
    eps=1e-5,
    ensemble=True,
    anscombe=True,
    gene_scaling=True,
    **kwargs,
):
    """
    Improved MAGIC style denoising with correct inverse transformation and optional
    Anscombe variance‑stabilising transform and gene‑wise scaling.
    
    Parameters are largely compatible with the original implementation; the new
    arguments ``anscombe`` and ``gene_scaling`` enable additional refinements.
    
    Returns
    -------
    denoised_X : ndarray
        Denoised (float) count matrix with the same shape as ``X``.
    """
    # ----------------------------------------------------------------------
    # 1. Input handling
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)  # dense float64 matrix
    n_cells, n_genes = X.shape

    # ----------------------------------------------------------------------
    # 2. Variance‑stabilising transform
    # ----------------------------------------------------------------------
    if anscombe:
        # Anscombe transform for Poisson data: sqrt(x + 3/8)
        offset = 3.0 / 8.0
        X_vst = np.sqrt(X + offset)
    else:
        X_vst = np.sqrt(X)

    # Library‑size normalisation in VST‑space (rows sum to 1)
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst, rescale=1, return_library_size=True
    )  # libsize_vst is the original row sums in VST‑space

    # ----------------------------------------------------------------------
    # 3. Hyper‑parameter defaults
    # ----------------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        n_pca = None

    if solver is None:
        solver = _choose_solver(n_cells)

    # ----------------------------------------------------------------------
    # 4. Build affinity graph (graphtools)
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
    diff_op = graph.diff_op   # row‑stochastic diffusion operator (sparse)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells}, genes={n_genes}, knn={knn}, "
            f"t={t}, solver={solver}, diff_op nnz={diff_op.nnz}"
        )

    # ----------------------------------------------------------------------
    # 5. Diffusion (ensemble of short + long if requested)
    # ----------------------------------------------------------------------
    data = X_norm  # we diffuse the normalised VST matrix directly

    def _diffuse(mat):
        """One diffusion step."""
        if sp.issparse(diff_op):
            return diff_op.dot(mat)
        else:
            return np.dot(diff_op, mat)

    # short diffusion (t = 1)
    short = _diffuse(data)

    # long diffusion (t steps)
    if t <= 0:
        long = data.copy()
    else:
        long = data.copy()
        for _ in range(t):
            long = _diffuse(long)

    if ensemble:
        # Blend short and long diffusions. The longer diffusion gets a bit more weight.
        w_long = 0.6
        w_short = 1.0 - w_long
        diffused = w_short * short + w_long * long
    else:
        diffused = long

    # ----------------------------------------------------------------------
    # 6. Inverse VST and rescaling to raw‑count space
    # ----------------------------------------------------------------------
    # Undo the row‑stochastic normalisation: multiply by original VST library size
    # (this yields a matrix in the VST domain, i.e. sqrt‑transformed counts)
    sqrt_counts_est = diffused * libsize_vst[:, None]   # shape (cells, genes)

    # Inverse transform back to counts
    if anscombe:
        denoised = np.square(sqrt_counts_est) - offset
    else:
        denoised = np.square(sqrt_counts_est)

    # Numerical safety: ensure non‑negative values
    denoised = np.maximum(denoised, eps)

    # ----------------------------------------------------------------------
    # 7. Gene‑wise scaling to preserve original gene totals (optional)
    # ----------------------------------------------------------------------
    if gene_scaling:
        # Compute original and imputed gene sums
        gene_sum_raw = X.sum(axis=0)           # shape (genes,)
        gene_sum_imp = denoised.sum(axis=0)    # shape (genes,)
        # Avoid division by zero
        mask = gene_sum_imp > 0
        scaling = np.ones_like(gene_sum_raw, dtype=np.float64)
        scaling[mask] = gene_sum_raw[mask] / gene_sum_imp[mask]
        # Apply column‑wise scaling
        denoised = denoised * scaling[None, :]

        # Clip again after scaling
        denoised = np.maximum(denoised, eps)

    # ----------------------------------------------------------------------
    # 8. Optional blending with raw counts (typically disabled for Poisson)
    # ----------------------------------------------------------------------
    if blend_raw:
        # Both matrices are on the raw count scale
        denoised = blend_alpha * denoised + (1.0 - blend_alpha) * X

    # ----------------------------------------------------------------------
    # 9. Return denoised matrix
    # ----------------------------------------------------------------------
    return denoised
