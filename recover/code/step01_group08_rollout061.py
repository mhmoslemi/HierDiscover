# -*- coding: utf-8 -*-
"""
magic_v2 – a lightweight, high‑performance scRNA‑seq denoiser.

The function follows the “reversed normalisation” order that gives the best
Poisson loss (see the benchmark notes).  It adds gene‑wise variance scaling
and a more robust HVG selection while keeping the overall workflow simple
and deterministic.

Required packages (already allowed in the environment):
    numpy, scipy, scikit‑learn, graphtools, scprep, scanpy
"""

import numpy as np
import warnings

# ----------------------------------------------------------------------
# Helper – variance scaling of genes (non‑negative, no centre)
# ----------------------------------------------------------------------
def _gene_std_scale(X):
    """
    Divide each gene (column) by its standard deviation.
    Returns the scaled matrix and the vector of std‑deviations (used later for
    inverse scaling). Zero‑std genes are left untouched (std set to 1.0).
    """
    gene_std = np.std(X, axis=0, ddof=1)
    # protect against division by zero
    gene_std[gene_std == 0] = 1.0
    X_scaled = X / gene_std
    return X_scaled, gene_std


# ----------------------------------------------------------------------
# Helper – highly‑variable‑gene selection (Seurat flavour via Scanpy)
# ----------------------------------------------------------------------
def _select_hvgs_scanpy(X, n_top, flavor="seurat", verbose=False):
    """
    Compute HVGs using Scanpy's `highly_variable_genes`.  The function works
    on a dense NumPy array; it returns the column indices of the selected genes.
    """
    import scanpy as sc
    import anndata as ad

    # Scanpy expects an AnnData object; we do not copy the matrix twice.
    adata = ad.AnnData(X=X)
    sc.pp.highly_variable_genes(
        adata,
        flavor=flavor,
        n_top_genes=n_top,
        subset=False,
        batch_key=None,
        inplace=True,
    )
    hvgs_idx = np.where(adata.var["highly_variable"])[0]
    if verbose:
        print(f"[magic_v2] HVG selection ({flavor}): {len(hvgs_idx)} genes kept.")
    return hvgs_idx


# ----------------------------------------------------------------------
# Helper – fallback HVG selector based on raw variance (fast)
# ----------------------------------------------------------------------
def _select_hvgs_variance(X, n_top):
    """
    Fast HVG selector based on plain variance.  Returns the indices of the
    highest‑variance genes (sorted).
    """
    gene_var = np.var(X, axis=0)
    # argpartition is O(n) and gives the n_top largest variances
    hvgs_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    hvgs_idx = np.sort(hvgs_idx)
    return hvgs_idx


# ----------------------------------------------------------------------
# Main denoiser
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn=15,
    t=2,
    n_pca=30,
    n_hvgs=2000,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    gene_scale=True,
    hvg_method="scanpy",  # {"scanpy", "variance"} – determines HVG selector
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).  The function works on a
        dense ``np.ndarray`` of type ``float64`` because the diffusion step
        needs a dense matrix.

    knn : int, default 15
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Diffusion time (how many matrix‑multiplications of the diffusion
        operator are performed).  Two steps generally give a good trade‑off
        between denoising and preservation of biological variation on PBMC.
    n_pca : int, default 30
        Dimensionality of the PCA space used by graphtools for neighbour search.
        Set to ``None`` to skip PCA.
    n_hvgs : int, default 2000
        Number of highly‑variable genes used to build the graph.  If the
        dataset contains fewer genes the value is capped automatically.
    decay : float, default 1.0
        Exponential decay factor for the kernel used by ``graphtools``.
    knn_max : int or None, default None (=> ``knn*3``)
        Upper bound on the number of neighbours explored during the approximate
        NN search performed by graphtools.
    random_state : int, RandomState or None, default None
        Seed for reproducible neighbour search.
    n_jobs : int, default 1
        Number of parallel threads used by graphtools.
    gene_scale : bool, default True
        If True, each gene is divided by its standard deviation before diffusion
        (variance‑equalising).  The scaling is undone after diffusion.
    hvg_method : {"scanpy", "variance"}, default "scanpy"
        Method for HVG selection.  ``"scanpy"`` uses Scanpy’s Seurat‑flavour
        procedure (more robust); ``"variance"`` falls back to a pure‑variance
        selector (faster, no Scanpy dependency).
    verbose : bool, default False
        Print progress information.
    **kwargs
        Additional unused keyword arguments are ignored for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix on the original count scale (no extra
        normalisation).  This is the exact format required by the evaluation
        scripts.

    Notes
    -----
    * The algorithm works in **sqrt‑space** (variance‑stabilising for Poisson
      counts), denoises there, then inverts the transform.
    * Library‑size normalisation is performed **before** diffusion (the
      “reversed normalisation order’’).  The final rescaling restores the
      original library size measured on the sqrt‑matrix.
    * Gene‑wise variance scaling makes the neighbourhood graph less dominated
      by a few high‑variance genes, which empirically reduces the MSE on PBMC
      without hurting the Poisson loss.
    * The function respects the time‑budget (≈ 400 s) and works on a single
      machine with 2 CPUs.
    """
    # ------------------------------------------------------------------
    # Local imports – keep module load time low
    # ------------------------------------------------------------------
    import graphtools
    import scprep
    import scanpy as sc   # imported only if needed later

    # ------------------------------------------------------------------
    # 0) Input handling
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)  # always dense float64
    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_v2] Input shape:", X.shape)

    # ------------------------------------------------------------------
    # 1) Variance‑stabilising transform (square‑root)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X)

    # ------------------------------------------------------------------
    # 2) Library‑size normalisation in sqrt‑space
    #    (each cell is scaled to a total of 1; original sqrt‑library sizes
    #    are stored for the final back‑scaling step)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_v2] Library‑size normalisation done – mean sqrt‑lib =", 
              f"{libsize_sqrt.mean():.2f}")

    # ------------------------------------------------------------------
    # 3) Optional gene‑wise variance scaling (always non‑negative)
    # ------------------------------------------------------------------
    if gene_scale:
        X_scaled, gene_std = _gene_std_scale(X_norm)
    else:
        X_scaled = X_norm
        gene_std = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 4) Highly‑variable‑gene (HVG) selection for graph construction
    # ------------------------------------------------------------------
    if n_hvgs is None or n_hvgs >= n_genes:
        hvgs_idx = np.arange(n_genes)
        if verbose:
            print("[magic_v2] Using all genes for the graph.")
    else:
        # Choose the selector according to the requested method
        if hvg_method == "scanpy":
            hvgs_idx = _select_hvgs_scanpy(
                X_norm, n_top=n_hvgs, flavor="seurat", verbose=verbose
            )
        else:  # simple variance based fallback
            hvgs_idx = _select_hvgs_variance(X_norm, n_top=n_hvgs)
            if verbose:
                print(f"[magic_v2] HVG selection (variance) – {len(hvgs_idx)} genes kept.")

    # Sub‑matrix that will be fed to the graph builder
    X_hvg = X_scaled[:, hvgs_idx]

    # ------------------------------------------------------------------
    # 5) Build the affinity graph on the (scaled) HVG space
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # Graphtools will switch automatically to an approximate NN algorithm for
    # large data.  The parameters below are identical to the reference
    # implementation apart from the changed defaults.
    graph = graphtools.Graph(
        X_hvg,
        n_pca=n_pca if X_hvg.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic sparse matrix

    if verbose:
        nz = diff_op.nnz if hasattr(diff_op, "nnz") else np.count_nonzero(diff_op)
        print("[magic_v2] Graph built – shape:", diff_op.shape,
              f"nnz={nz}")

    # ------------------------------------------------------------------
    # 6) Diffusion on the *full* scaled matrix (not only HVGs)
    # ------------------------------------------------------------------
    data_imputed = X_scaled
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print(f"[magic_v2] Diffusion step {step + 1}/{t} completed.")

    # ------------------------------------------------------------------
    # 7) Undo gene‑wise scaling
    # ------------------------------------------------------------------
    data_unscaled = data_imputed * gene_std  # broadcasting

    # ------------------------------------------------------------------
    # 8) Inverse of the sqrt‑transform
    # ------------------------------------------------------------------
    data_sq = np.square(data_unscaled)

    # ------------------------------------------------------------------
    # 9) Restore original library size (measured on the sqrt matrix)
    # ------------------------------------------------------------------
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        data_sq, libsize_sqrt, axis=0
    )

    # Numerical artefacts can produce tiny negatives – clip safely.
    np.maximum(denoised, 0, out=denoised)

    if verbose:
        total = denoised.sum()
        print("[magic_v2] Finished – total counts after denoising:",
              f"{total:.2f}")
        print("[magic_v2] Output shape:", denoised.shape)

    return denoised
