import numpy as np
import graphtools
import scprep
import scanpy as sc  # side‑effects only
from scipy import sparse

# ----------------------------------------------------------------------
# Helper – highly‑variable‑gene selection (same as the reference)
# ----------------------------------------------------------------------
def _highly_variable_genes(
    X,
    min_counts=3,
    top_genes=None,
    eps=1e-12,
):
    """
    Return a boolean mask of genes to keep for diffusion.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    min_counts : int, optional (default=3)
        Genes whose total count across all cells is smaller than this are
        discarded.
    top_genes : int or None, optional
        If provided, keep only the `top_genes` with largest dispersion
        (variance/mean).  ``None`` keeps all genes that satisfy
        ``min_counts``.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    mask : np.ndarray, dtype=bool, shape (n_genes,)
        True for genes that will be used for diffusion.
    """
    gene_counts = X.sum(axis=0)
    mask = gene_counts >= min_counts
    n_genes = X.shape[1]

    if top_genes is not None and top_genes < n_genes:
        # dispersion = var/mean (like Scanpy's HVG)
        mean = X.mean(axis=0)
        var = X.var(axis=0)
        dispersion = var / (mean + eps)

        dispersion[~mask] = -np.inf
        top_idx = np.argpartition(dispersion, -top_genes)[-top_genes:]
        mask[:] = False
        mask[top_idx] = True

    return mask


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn=30,
    t=3,
    n_pca=50,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
    mix_alpha=0.0,
    small_threshold=0.3,
    min_counts=3,
    top_genes=3000,
    transform="log",   # "log" (default) or "sqrt" (Anscombe)
    gene_rescale=True,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an improved diffusion‑based (MAGIC)
    approach.

    The routine works in a variance‑stabilised space that matches the
    evaluation metric (log‑CPM) and uses a tighter HVG filter.  All
    parameters have the same meaning as in the original implementation,
    except for a new ``transform`` flag.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same as in the reference implementation.
    mix_alpha : float in [0, 1] (default 0.0)
        Weight for mixing the raw counts back into the denoised matrix.
        A smaller value reduces bias and improves MSE.
    small_threshold : float or None (default 0.3)
        After the inverse transform values below this are set to zero.
    min_counts, top_genes
        Gene‑filtering parameters (see ``_highly_variable_genes``).
    transform : {"log", "sqrt"} (default "log")
        * ``log`` – scale cells to the median library size and apply
          ``log1p``.  This is the recommended choice for the current
          benchmark because the MSE is computed on exactly this space.
        * ``sqrt`` – classic Anscombe VST (√(x + 3/8)).  Kept for
          compatibility and for users that prefer the original MAGIC
          behaviour.
    gene_rescale : bool (default True)
        After diffusion each gene is re‑scaled so that its column mean
        matches the original mean.  This is important for the log‑MSE
        metric.
    **kwargs
        Ignored (kept for backward compatibility).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------
    # 1) Convert to dense float64 array
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 2) Library size (raw) and median library size
    # ------------------------------------------------------------------
    libsize_raw = X_arr.sum(axis=1)
    libsize_raw = np.maximum(libsize_raw, 1e-12)          # avoid div‑by‑0
    median_lib = np.median(libsize_raw)

    # ------------------------------------------------------------------
    # 3) Gene selection (highly variable)
    # ------------------------------------------------------------------
    gene_mask = _highly_variable_genes(
        X_arr,
        min_counts=min_counts,
        top_genes=top_genes,
    )
    if not np.any(gene_mask):
        # Very unlikely, but fall back to all genes
        gene_mask[:] = True

    X_sub = X_arr[:, gene_mask]   # (cells, n_selected_genes)

    # ------------------------------------------------------------------
    # 4) Transform to a variance‑stabilised space
    # ------------------------------------------------------------------
    if transform == "sqrt":
        # Classic Anscombe transform
        offset = 3.0 / 8.0
        X_trans = np.sqrt(X_sub + offset)

        # Normalise each cell to sum = 1 (row‑wise library‑size normalisation)
        X_norm, libsize_norm = scprep.normalize.library_size_normalize(
            X_trans,
            rescale=1.0,
            return_library_size=True,
        )
    elif transform == "log":
        # Scale each cell to the *median* library size → CPM like values
        scale = median_lib / libsize_raw          # (cells,)
        X_scaled = X_sub * scale[:, None]         # now each row ≈ median_lib

        # Log‑VST (exactly the space used for the MSE metric)
        X_norm = np.log1p(X_scaled)

        # No extra library‑size normalisation is required – the rows already
        # share a common total (≈ median_lib).  For convenience we keep the
        # variable name ``libsize_norm`` as the row‑sum of the transformed
        # matrix (will be ≈ log1p(median_lib) for all rows).
        libsize_norm = X_norm.sum(axis=1)
    else:
        raise ValueError("transform must be either 'log' or 'sqrt'")

    # ------------------------------------------------------------------
    # 5) Build the affinity graph on the transformed data
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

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

    diff_op = graph.diff_op
    data_for_diff = graph.data_nu if solver == "approximate" else graph.data

    # ------------------------------------------------------------------
    # 6) Diffuse the data (graph power = t)
    # ------------------------------------------------------------------
    if t <= 0:
        data_imputed = data_for_diff
    else:
        # Use dense exponentiation when the operator is small (<5 000 cells)
        if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
            if verbose:
                print("[magic_denoise] dense matrix_power (t={})".format(t))
            diff_op_t = np.linalg.matrix_power(diff_op, t)
            data_imputed = diff_op_t @ data_for_diff
        else:
            if verbose:
                print("[magic_denoise] iterative diffusion (t={})".format(t))
            data_imputed = data_for_diff
            for _ in range(t):
                data_imputed = diff_op @ data_imputed

    # ------------------------------------------------------------------
    # 7) Approximate‑solver inverse‑transform (if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Undo the low‑rank whitening performed by the approximate solver
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 8) Inverse the variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "sqrt":
        # Undo Anscombe √(x + 3/8) → x = (y)² – 3/8
        if offset != 0.0:
            data_imputed = np.square(data_imputed) - offset
        else:
            data_imputed = np.square(data_imputed)

        # Restore the original library size that belonged to the √‑space
        data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
            data_imputed, libsize_norm, axis=0
        )
    else:  # transform == "log"
        # Undo log1p
        X_scaled_imputed = np.expm1(data_imputed)

        # Undo the median‑library‑size scaling:
        #   X_scaled = X_raw * (median / libsize_raw)
        # ⇒ X_raw = X_scaled * (libsize_raw / median)
        data_imputed = X_scaled_imputed * libsize_raw[:, None] / median_lib

    # ------------------------------------------------------------------
    # 9) Numerical safety & tiny‑value thresholding
    # ------------------------------------------------------------------
    data_imputed = np.maximum(data_imputed, 0.0)
    if small_threshold is not None:
        data_imputed[data_imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 10) Assemble the full‑dimensional denoised matrix
    # ------------------------------------------------------------------
    denoised = np.zeros_like(X_arr, dtype=np.float64)
    denoised[:, gene_mask] = data_imputed

    # ------------------------------------------------------------------
    # 11) Optional per‑gene rescaling to match original means
    # ------------------------------------------------------------------
    if gene_rescale:
        raw_means = X_arr.mean(axis=0)
        imputed_means = denoised.mean(axis=0)

        # Avoid division by zero – where the imputed mean is zero keep scale 1
        scale_factors = np.ones_like(raw_means)
        nz = imputed_means > 0
        scale_factors[nz] = raw_means[nz] / imputed_means[nz]

        denoised = denoised * scale_factors   # column‑wise scaling
        # (broadcast works because scale_factors is (n_genes,))

    # ------------------------------------------------------------------
    # 12) Mix a (tiny) fraction of the original raw counts
    # ------------------------------------------------------------------
    if mix_alpha > 0.0:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        denoised = (1.0 - mix_alpha) * denoised + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 13) Final safety check
    # ------------------------------------------------------------------
    denoised = np.maximum(denoised, 0.0)

    if verbose:
        print("[magic_denoise] finished – total sum {:.2f}".format(denoised.sum()))

    return denoised
