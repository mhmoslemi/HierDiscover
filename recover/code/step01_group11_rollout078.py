import numpy as np
import scipy.sparse
import scprep
import graphtools
import anndata
import sklearn.metrics


def magic_denoise(X, **kwargs):
    """
    Denoise raw scRNA‑seq count matrix with a MAGIC‑style diffusion
    pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (can be numpy, scipy sparse, or any type that
        ``scprep.utils.toarray`` can handle).

    **kwargs
        Hyper‑parameters (all optional)

        - knn (int) – number of neighbours for the affinity graph (default 15)
        - t   (int) – diffusion steps (default 3 – a little more smoothing)
        - n_pca (int or None) – dimensionality of the PCA used for graph
          construction (default 30)
        - solver (str) – ``'exact'`` (full‑dimensional diffusion) or
          ``'approximate'`` (diffuse in PCA space) (default ``'exact'``)
        - decay (float) – exponential decay for the kernel (default 1.0)
        - knn_max (int or None) – maximum neighbours examined (default 3*knn)
        - random_state (int or None) – reproducibility seed (default None)
        - n_jobs (int) – parallelism for graph construction (default 2)
        - gene_scaling (bool) – divide each gene by its mean after the √‑norm
          (default True)
        - eps (float) – tiny constant added before the final square (default 0.0)
        - verbose (bool) – print progress (default False)
        - gene_min_counts (int) – genes with a total count smaller than this
          are omitted from the diffusion step (default 0 → keep all genes)
        - zero_thresh (float) – after the final count‑scale, values < this are
          forced to zero (default 0.0, i.e. no truncation)
        - self_weight (float) – convex weight of the original normalised matrix
          in the final imputed matrix (0 → no blending, 0.2 is a typical safe
          value) (default 0.0)

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) counts, same shape as the input.
    """
    # ------------------------------------------------------------------
    # 1)  Parse hyper‑parameters
    # ------------------------------------------------------------------
    knn = kwargs.get("knn", 15)
    t = kwargs.get("t", 3)                     # a little more smoothing
    n_pca = kwargs.get("n_pca", 30)
    solver = kwargs.get("solver", "exact")
    decay = kwargs.get("decay", 1.0)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 2)
    gene_scaling = kwargs.get("gene_scaling", True)
    eps = kwargs.get("eps", 0.0)
    verbose = kwargs.get("verbose", False)

    # optional “tricks”
    gene_min_counts = kwargs.get("gene_min_counts", 0)   # 0 → keep all genes
    zero_thresh = kwargs.get("zero_thresh", 0.0)        # post‑scale truncation
    self_weight = kwargs.get("self_weight", 0.0)        # blend original matrix

    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 2)  Load data to a dense float64 array (scprep handles sparsity)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 3)  Optional gene filtering (remove pure‑noise genes)
    # ------------------------------------------------------------------
    if gene_min_counts > 0:
        gene_sum = X_arr.sum(axis=0)
        gene_mask = gene_sum >= gene_min_counts
        if verbose:
            kept = gene_mask.sum()
            print(f"[magic_denoise] gene filter – keeping {kept}/{n_genes} genes")
        # If no gene passes the filter we fall back to using all genes
        if kept == 0:
            gene_mask = np.ones(n_genes, dtype=bool)
    else:
        gene_mask = np.ones(n_genes, dtype=bool)

    X_work = X_arr[:, gene_mask]               # subset used for diffusion

    # ------------------------------------------------------------------
    # 4)  √‑transform  (variance stabilisation for Poisson data)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] applying sqrt transform")
    X_sqrt = np.sqrt(X_work)

    # ------------------------------------------------------------------
    # 5)  Library‑size normalisation (row‑sum → 1)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] library‑size normalising (row‑sum = 1)")
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # libsize = Σ sqrt(counts) per cell (shape (n_cells,))

    # ------------------------------------------------------------------
    # 6)  Optional gene‑wise mean scaling (unit mean per gene)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise mean scaling")
        gene_means = np.mean(X_norm, axis=0)
        # Guard against division by zero (genes that are all‑zero after step 5)
        gene_means[gene_means == 0] = 1.0
        X_scaled = X_norm / gene_means
    else:
        gene_means = None
        X_scaled = X_norm

    # ------------------------------------------------------------------
    # 7)  Build the k‑NN affinity graph
    # ------------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] building graph (knn={knn}, n_pca={n_pca})")
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if (n_pca is not None and X_scaled.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=False,
    )

    # ------------------------------------------------------------------
    # 8)  Choose the matrix on which diffusion will be performed
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Diffuse in PCA‑projected space – faster, slightly lossy
        data = graph.data_nu
        if verbose:
            print("[magic_denoise] using approximate solver (PCA‑projected data)")
    else:
        # Exact diffusion in the original gene space
        data = scprep.utils.toarray_or_spmatrix(graph.data)
        if verbose:
            print("[magic_denoise] using exact solver (full‑dimensional data)")

    # ------------------------------------------------------------------
    # 9)  Diffusion (t repeated multiplications by the diffusion operator)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                     # row‑stochastic (CSR)
    data_imputed = data.astype(np.float64, copy=True)

    if verbose:
        print(f"[magic_denoise] diffusion – t={t} steps")
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print(f"   step {step+1}/{t}, row‑sum≈{data_imputed.sum(axis=1).mean():.4f}")

    # ------------------------------------------------------------------
    # 10)  Optional convex blend with the original normalised matrix
    # ------------------------------------------------------------------
    if self_weight > 0.0:
        if verbose:
            print(f"[magic_denoise] blending with original matrix (weight={self_weight:.2f})")
        data_imputed = (1.0 - self_weight) * data_imputed + self_weight * X_scaled

    # ------------------------------------------------------------------
    # 11)  Map back to gene space if we diffused a PCA‑projected matrix
    # ------------------------------------------------------------------
    if solver == "approximate":
        if verbose:
            print("[magic_denoise] inverse‑transform from PCA space")
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 12)  Undo the gene‑wise scaling (if applied)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] reverting gene scaling")
        data_imputed = data_imputed * gene_means

    # ------------------------------------------------------------------
    # 13)  (Optional) zero‑out tiny entries before the sqrt‑inverse
    # ------------------------------------------------------------------
    # The entries here are still on the √‑normalised scale (row‑sums ≈ 1).
    # Setting a tiny threshold here is equivalent to forcing the final
    # count‑level prediction below the corresponding count‑threshold to 0.
    # By default `zero_thresh` is 0 → no truncation.
    if zero_thresh > 0.0:
        # Convert the count‑threshold back to the √‑scale:
        sqrt_thresh = np.sqrt(zero_thresh)
        low_mask = data_imputed < sqrt_thresh
        if verbose:
            n_low = low_mask.sum()
            print(f"[magic_denoise] truncating {n_low} entries below sqrt({zero_thresh})")
        data_imputed[low_mask] = 0.0

    # ------------------------------------------------------------------
    # 14)  Inverse of the √‑transform (square) + optional epsilon
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] applying inverse √‑transform (square)")
    if eps != 0.0:
        data_imputed = np.square(data_imputed + eps)
    else:
        data_imputed = np.square(data_imputed)

    # ------------------------------------------------------------------
    # 15)  Rescale to the original library sizes (the *correct* factor is
    #     libsize² because we have taken a square‑root earlier)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] restoring original library sizes")
    scale_factor = np.square(libsize)                     # shape (n_cells,)
    denoised_sub = data_imputed * scale_factor[:, None]   # broadcasting

    # ------------------------------------------------------------------
    # 16)  Post‑diffusion truncation of very low counts (helps Poisson loss)
    # ------------------------------------------------------------------
    if zero_thresh > 0.0:
        low_cnt = denoised_sub < zero_thresh
        denoised_sub[low_cnt] = 0.0
        if verbose:
            print(f"[magic_denoise] final truncation – {low_cnt.sum()} entries set to 0")

    # ------------------------------------------------------------------
    # 17)  Re‑insert any filtered‑out genes (as exact zeros)
    # ------------------------------------------------------------------
    if gene_mask.all():
        denoised = denoised_sub
    else:
        denoised = np.zeros((n_cells, n_genes), dtype=np.float64)
        denoised[:, gene_mask] = denoised_sub

    # ------------------------------------------------------------------
    # 18)  Final safety – non‑negative, finite
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)
    np.nan_to_num(denoised, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    if verbose:
        print("[magic_denoise] done – shape:", denoised.shape)

    return denoised
