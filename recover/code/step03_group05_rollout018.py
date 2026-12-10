# -------------------------------------------------------------
# Imports
# -------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings

# -------------------------------------------------------------
# Helper functions – top level, no closures
# -------------------------------------------------------------

def _variance_stabilise_counts(X, use_anscombe=False):
    """
    Apply a variance‑stabilising transform to raw counts.
    Returns
    -------
    X_norm : np.ndarray (float32/float64) – rows sum to 1
    libsize : np.ndarray – sum of transformed counts per cell (used to invert)
    X_trans : np.ndarray – the transformed (sqrt or Anscombe) matrix
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # 2 * sqrt(x + 3/8)
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)

    # Row‑normalise to sum‑to‑one while returning the original library sizes
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize, X_trans


def _inverse_variance_transform(X_normed, libsize, use_anscombe=False):
    """
    Invert the VST applied in ``_variance_stabilise_counts``.
    """
    if use_anscombe:
        # (x/2)^2 - 3/8, clip at zero
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        np.clip(X_inv, 0.0, None, out=X_inv)
    else:
        X_inv = np.square(X_normed)

    denoised = X_inv * libsize[:, np.newaxis]
    return denoised


def _select_knn_default(n_cells):
    """Heuristic default for the number of neighbours."""
    return max(15, int(np.sqrt(n_cells)))


def _select_hvg_dispersion(
    X_trans,
    n_hvg,
    min_gene_mean=0.1,
    n_bins=20,
    eps=1e-12,
):
    """
    Dispersion‑based highly‑variable‑gene selection (Seurat‑style).
    X_trans : (cells × genes) – VST‑transformed matrix (sqrt or Anscombe)
    Returns
    -------
    idx : np.ndarray of shape (min(n_hvg, n_genes),) – gene indices
    """
    n_genes = X_trans.shape[1]
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes, dtype=np.int64)

    # Gene statistics on the VST data
    gene_means = X_trans.mean(axis=0)
    gene_vars = X_trans.var(axis=0)

    # Dispersion = variance / mean
    dispersion = gene_vars / (gene_means + eps)

    # Mask low‑mean genes – they tend to have inflated dispersion due to noise
    low_mean_mask = gene_means < min_gene_mean
    dispersion[low_mean_mask] = -np.inf

    # Bin genes by log10(mean) to normalise dispersion per expression level
    log_means = np.log10(gene_means + eps)
    # Quantile bin edges, ignore -inf rows (they will fall into first bin)
    bin_edges = np.quantile(log_means[~low_mean_mask], np.linspace(0, 1, n_bins + 1))
    # Ensure monotonic edges
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    bin_idx = np.digitize(log_means, bin_edges) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    # Compute median & MAD of dispersion in each bin
    median_disp = np.zeros(n_bins)
    mad_disp = np.ones(n_bins)  # avoid division by zero
    for i in range(n_bins):
        bin_disp = dispersion[bin_idx == i]
        if bin_disp.size > 0:
            median_disp[i] = np.median(bin_disp)
            mad_disp[i] = np.median(np.abs(bin_disp - median_disp[i]))
            # Guard against MAD == 0
            if mad_disp[i] == 0:
                mad_disp[i] = 1.0

    # Normalised (z‑score) dispersion
    norm_disp = (dispersion - median_disp[bin_idx]) / (mad_disp[bin_idx] + eps)

    # Select top‑n_hvg genes by normalised dispersion
    top_idx_unsorted = np.argpartition(-norm_disp, n_hvg)[:n_hvg]
    sorted_idx = top_idx_unsorted[np.argsort(-norm_disp[top_idx_unsorted])]
    return sorted_idx.astype(np.int64)


def _build_diffusion_graph(
    X_norm,
    knn=30,
    n_pca=50,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
):
    """
    Build a GraphTools diffusion graph from a rows‑sum‑to‑one matrix.
    """
    if knn_max is None:
        knn_max = knn * 3

    # Graphtools will internally perform a PCA (if n_pca is not None)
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
    return graph


def _diffuse_expression_direct(diff_op, X, t):
    """
    Perform `t` diffusion steps by repeated multiplication.
    """
    if t <= 0:
        return X
    out = X
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _maybe_cast_to_float32(arr):
    """
    Cast to float32 when feasible – saves memory and speeds up diffusion.
    """
    # 1e8 elements ≈ 400 MiB in float32, safe to stay float32 up to that size.
    if arr.size <= 1e8:
        return arr.astype(np.float32, copy=False)
    return arr  # keep float64 for huge matrices


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(X, **kwargs):
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC‑style) pipeline.

    The function improves on the reference implementation by
    * using the Anscombe VST by default,
    * employing a dispersion‑based highly‑variable‑gene selection,
    * blending the original and diffused signals more conservatively,
    * and minor speed/robustness tweaks.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    **kwargs : optional
        knn, t, n_pca, decay, knn_max, random_state, n_jobs,
        blend, use_anscombe, solver, n_hvg, min_gene_mean,
        dispersion_bins, verbose, etc.
        Unrecognised keys are ignored for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes), dtype float64
        Denoised count matrix (the evaluator performs its own normalisation).
    """
    # -----------------------------------------------------------------
    # 0️⃣  Basic preparation -------------------------------------------------
    # -----------------------------------------------------------------
    # Convert to dense ndarray (required by downstream steps)
    X = scprep.utils.toarray(X)
    n_cells, n_genes = X.shape

    # -----------------------------------------------------------------
    # Extract hyper‑parameters with sensible defaults
    # -----------------------------------------------------------------
    knn = kwargs.get("knn", None)
    if knn is None:
        knn = _select_knn_default(n_cells)

    t = int(kwargs.get("t", 3))
    n_pca = int(kwargs.get("n_pca", 50))
    decay = float(kwargs.get("decay", 1.0))
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = int(kwargs.get("n_jobs", 2))

    blend = float(kwargs.get("blend", 0.5))
    use_anscombe = bool(kwargs.get("use_anscombe", True))
    solver = kwargs.get("solver", "exact")

    n_hvg = kwargs.get("n_hvg", None)  # will be set to min(2000, n_genes) later
    min_gene_mean = float(kwargs.get("min_gene_mean", 0.1))
    dispersion_bins = int(kwargs.get("dispersion_bins", 20))

    verbose = bool(kwargs.get("verbose", False))

    # -----------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Anscombe or √)
    # -----------------------------------------------------------------
    X_norm, libsize, X_trans = _variance_stabilise_counts(X, use_anscombe=use_anscombe)

    # Cast to float32 when matrix is modestly sized – reduces memory
    X_norm = _maybe_cast_to_float32(X_norm)

    # -----------------------------------------------------------------
    # 2️⃣  Highly‑variable‑gene selection on the VST‑transformed data
    # -----------------------------------------------------------------
    if n_hvg is None:
        n_hvg = min(2000, n_genes)
    hvg_idx = _select_hvg_dispersion(
        X_trans,
        n_hvg=n_hvg,
        min_gene_mean=min_gene_mean,
        n_bins=dispersion_bins,
    )

    X_norm_hvg = X_norm[:, hvg_idx]

    # -----------------------------------------------------------------
    # 3️⃣  Build the diffusion graph on the HVG representation
    # -----------------------------------------------------------------
    # Suppress harmless GraphTools warnings (e.g. about duplicate edges)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = _build_diffusion_graph(
            X_norm_hvg,
            knn=knn,
            n_pca=n_pca,
            decay=decay,
            knn_max=knn_max,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    # -----------------------------------------------------------------
    # 4️⃣  Diffuse the full normalised expression matrix
    # -----------------------------------------------------------------
    if solver == "exact":
        # Direct diffusion on the dense (cells × genes) matrix
        X_diffused = _diffuse_expression_direct(graph.diff_op, X_norm, t)
    else:
        # Low‑dimensional diffusion then back‑projection (fallback for huge data)
        low_rep = graph.data_nu if hasattr(graph, "data_nu") else graph.data
        low_diffused = _diffuse_expression_direct(graph.diff_op, low_rep, t)
        X_diffused = graph.inverse_transform(low_diffused, columns=None)

    # -----------------------------------------------------------------
    # 5️⃣  Blend original and diffused representations
    # -----------------------------------------------------------------
    if blend <= 0.0:
        X_blended = X_norm
    elif blend >= 1.0:
        X_blended = X_diffused
    else:
        X_blended = blend * X_diffused + (1.0 - blend) * X_norm

    # -----------------------------------------------------------------
    # 6️⃣  Invert the variance‑stabilising transform
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        X_blended.astype(np.float64, copy=False),
        libsize,
        use_anscombe=use_anscombe,
    )

    # -----------------------------------------------------------------
    # 7️⃣  Post‑processing – clip tiny values, force non‑negativity
    # -----------------------------------------------------------------
    np.clip(denoised, 0.0, None, out=denoised)
    # Values that will be effectively zero after log1p‑normalisation
    denoised[denoised < 1e-3] = 0.0

    # -----------------------------------------------------------------
    # 8️⃣  Verbose diagnostics (optional)
    # -----------------------------------------------------------------
    if verbose:
        total_raw = float(X.sum())
        total_den = float(denoised.sum())
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] total raw counts   :", total_raw)
        print("[magic_denoise] total denoised    :", total_den)
        print("[magic_denoise] knn:", knn, "t:", t, "blend:", blend)
        print("[magic_denoise] n_hvg:", len(hvg_idx), "use_anscombe:", use_anscombe)

    # Ensure output is a plain float64 ndarray (required by the evaluator)
    return np.asarray(denoised, dtype=np.float64)
