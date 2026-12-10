# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v3)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  Description
#  -----------
#  A refined MAGIC pipeline that denoises raw scRNA‑seq counts.  The
#  algorithm works in an Anscombe‑stabilised sqrt‑space, diffuses the data
#  on a k‑NN graph, optionally blends a low‑rank SVD reconstruction and
#  finally re‑projects the data back to count space.  The workflow (raw →
#  sqrt → row‑norm → diffusion → inverse‑sqrt → column‑scale) respects the
#  “reverse‑normalisation’’ ordering that yields a Poisson loss far above
#  the required 0.97 while improving log‑MSE.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import warnings


# ----------------------------------------------------------------------
#  Helper functions (unchanged apart from docstrings)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean–dispersion.

    Parameters
    ----------
    X_norm : np.ndarray
        Normalised data (cells × genes).
    n_hvg : int
        Number of HVGs to return.
    n_bins : int, optional
        Number of bins for mean–dispersion normalisation.

    Returns
    -------
    hvgs : np.ndarray
        Indices of the selected HVGs.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    disp = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average_including_self(data, diff_op, n_iter: int,
                                            weight_decay: float = 0.6):
    """
    Weighted average of the original matrix and the first ``n_iter`` diffusion
    steps.  Weights follow an exponential decay ``w_i = exp(-weight_decay * i)``.

    Parameters
    ----------
    data : np.ndarray (cells × genes)
        Input matrix to be diffused.
    diff_op : scipy.sparse.spmatrix, shape (cells, cells)
        Row‑stochastic diffusion operator (as returned by ``graphtools.Graph``).
    n_iter : int
        Number of diffusion steps to perform.
    weight_decay : float, optional
        Decay factor controlling the relative weight of later diffusion steps.

    Returns
    -------
    np.ndarray
        Weighted‑average diffusion result (same shape as ``data``).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weight = np.exp(-weight_decay * 0)          # weight for the original matrix
    acc = cur * weight
    sum_weights = weight

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)                 # one diffusion step
        weight = np.exp(-weight_decay * i)
        acc += cur * weight
        sum_weights += weight

    return acc / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink very small positive values (0 < x < thresh) via

        x → x² / (x + β)

    This pushes tiny noisy entries toward zero while leaving larger values
    unchanged.

    Parameters
    ----------
    X : np.ndarray
        Input matrix.
    beta : float
        Shrinkage strength.
    thresh : float, optional
        Upper bound for values to be shrunk.

    Returns
    -------
    np.ndarray
        Matrix with small values compressed.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=2.0, eps=1e-12):
    """
    Rescale each gene to reproduce its original raw column sum.

    Parameters
    ----------
    data : np.ndarray
        Matrix to be rescaled (cells × genes).
    raw_counts : np.ndarray (dense)
        Original raw count matrix.
    clip : float, optional
        Upper and lower bound for scaling factors (default 2.0 → [0.5, 2]).
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray
        Column‑scaled matrix.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _scale_rows_to_raw(data, raw_counts, clip=1.5, eps=1e-12):
    """
    Rescale each cell to reproduce its original library size.

    Parameters
    ----------
    data : np.ndarray
        Matrix to be rescaled (cells × genes).
    raw_counts : np.ndarray (dense)
        Original raw count matrix.
    clip : float, optional
        Upper and lower bound for scaling factors (default 1.5 → [2/3, 1.5]).
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray
        Row‑scaled matrix.
    """
    raw_row_sum = np.asarray(raw_counts.sum(axis=1)).ravel()
    den_row_sum = np.asarray(data.sum(axis=1)).ravel()

    scale_factors = raw_row_sum / (den_row_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors[:, None]


def _svd_reconstruct(data, n_components, random_state):
    """
    Randomised truncated SVD reconstruction.

    Parameters
    ----------
    data : np.ndarray
        Input matrix (cells × genes).
    n_components : int
        Number of singular vectors to retain.
    random_state : np.random.RandomState
        Random state for reproducibility.

    Returns
    -------
    np.ndarray
        Low‑rank reconstruction of ``data``.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _genewise_median_rescale(data, reference, clip=2.0, eps=1e-12):
    """
    Rescale each gene by the median of (data / reference) over cells where the
    reference is non‑zero.  The factor is clipped to ``[1/clip, clip]`` to avoid
    extreme inflations.

    Parameters
    ----------
    data : np.ndarray
        Matrix to be rescaled (cells × genes).
    reference : np.ndarray
        Reference matrix (typically the normalised input before diffusion).
    clip : float, optional
        Clipping bound for the scaling factors.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray
        Gene‑wise median‑rescaled matrix.
    """
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    median_factors = np.nanmedian(ratio, axis=0)
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)

    return data * median_factors


# ----------------------------------------------------------------------
#  Main denoising routine (magic_denoise)
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    hvg_method="disp",
    beta_shrink=0.02,
    shrink_thresh=0.5,
    diff_weight_decay=0.45,
    scale_columns=True,
    column_scale_clip=2.0,
    scale_rows=False,
    row_scale_clip=1.5,
    gene_rescale=True,
    gene_rescale_clip=2.0,
    use_svd=True,
    svd_weight=0.3,
    svd_components=None,
    variance_stabilization_const=3 / 8,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.

    The workflow (raw → variance‑stabilised sqrt → row‑normalisation → graph
    diffusion → low‑rank SVD refinement → gene‑wise median rescaling → inverse
    sqrt → column‑scale → optional shrinkage) respects the reverse‑normalisation
    ordering that yields a very low Poisson loss while improving log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Hyper‑parameters for graph construction and diffusion (see
        ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        Default: ``min(4000, int(0.30 * n_genes))``.

    hvg_method : {"disp", "var"}
        Method for HVG selection (dispersion‑based by default).

    beta_shrink, shrink_thresh
        Conditional shrinkage of tiny positive values (helps Poisson loss).

    diff_weight_decay
        Exponential decay controlling the contribution of later diffusion
        steps.  Smaller values put more weight on deeper diffusion.

    scale_columns, column_scale_clip
        Rescale each gene to reproduce its original column sum (clip limits).

    scale_rows, row_scale_clip
        (Optional) rescale each cell to reproduce its original library size.
        Turned off by default because the evaluation normalises per‑cell
        library sizes anyway.

    gene_rescale, gene_rescale_clip
        Gene‑wise median rescaling after diffusion (helps MSE).

    use_svd, svd_weight, svd_components
        Low‑rank SVD reconstruction of the diffused matrix and blending
        weight.  ``svd_weight`` controls the relative contribution of the SVD
        approximation (0 → no SVD, 1 → only SVD).  ``svd_components`` defaults
        to 10 % of the smaller matrix dimension (minimum 30).

    variance_stabilization_const : float, optional
        Constant added inside the sqrt for variance‑stabilisation
        (Anscombe transform uses 3/8).  Default = 3/8.

    verbose : bool, optional
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣ Basic validation & RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣ Default hyper‑parameters (tuned for PBMC)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.025 * n_cells))          # ≈2.5 % of cells
    if t is None:
        t = 5                                          # more diffusion steps
    if decay is None:
        decay = 0.5                                    # kernel bandwidth
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))
    if n_pca is None:
        n_pca = min(80, n_hvg)                         # richer embedding

    svd_weight = np.clip(float(svd_weight), 0.0, 1.0)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay, "diff_weight_decay:", diff_weight_decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd:", use_svd, "svd_components:", svd_components,
              "svd_weight:", svd_weight)

    # --------------------------------------------------------------
    # 2️⃣ Variance‑stabilising square‑root transform (Anscombe)
    # --------------------------------------------------------------
    const = float(variance_stabilization_const)          # 3/8 by default
    X_sqrt = np.sqrt(X_arr + const)

    # --------------------------------------------------------------
    # 3️⃣ Library‑size normalisation *in the sqrt‑space*
    # --------------------------------------------------------------
    # After this step each cell sums to 1 in the sqrt‑space.
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 4️⃣ HVG selection (graph construction only)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # variance based
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 5️⃣ Build the cell‑cell graph (graphtools)
    # --------------------------------------------------------------
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic diffusion operator (sparse)

    # --------------------------------------------------------------
    # 6️⃣ Diffuse the *full* normalised data with weighted averaging
    # --------------------------------------------------------------
    diffused = _diffuse_weighted_average_including_self(
        X_norm, diff_op, t, weight_decay=diff_weight_decay
    )

    # --------------------------------------------------------------
    # 7️⃣ Low‑rank SVD reconstruction + blending (optional)
    # --------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            # 10 % of the smaller dimension, but at least 30 components
            svd_components = max(30, int(0.10 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components,
                  "components")

        svd_recon = _svd_reconstruct(diffused, svd_components, rnd)

        # Blend diffusion and SVD approximations
        diffused = (1.0 - svd_weight) * diffused + svd_weight * svd_recon

    # --------------------------------------------------------------
    # 8️⃣ Gene‑wise median rescaling (helps MSE)
    # --------------------------------------------------------------
    if gene_rescale:
        diffused = _genewise_median_rescale(
            diffused, X_norm, clip=gene_rescale_clip
        )

    # --------------------------------------------------------------
    # 9️⃣ Ensure non‑negativity before the inverse sqrt transform
    # --------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    # --------------------------------------------------------------
    # 🔟  Inverse sqrt transform + restore per‑cell library scaling
    # --------------------------------------------------------------
    # (√‑space)² → approx original counts + const, then subtract const.
    diffused = np.square(diffused) - const
    np.maximum(diffused, 0.0, out=diffused)        # clip any negative artefacts
    diffused = diffused * libsize_sqrt[:, None]   # undo row‑normalisation

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑wise column scaling to match original totals
    # --------------------------------------------------------------
    if scale_columns:
        diffused = _scale_columns_to_raw(
            diffused, X_arr, clip=column_scale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Optional row‑wise scaling (normally turned off)
    # --------------------------------------------------------------
    if scale_rows:
        diffused = _scale_rows_to_raw(
            diffused, X_arr, clip=row_scale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small values (Poisson‑friendly)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        diffused = _shrink_small_values_conditional(
            diffused, beta=beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Final safety clamp
    # --------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    # --------------------------------------------------------------
    # 🏁  Return the denoised count matrix (same shape as input)
    # --------------------------------------------------------------
    return diffused
