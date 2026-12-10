import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.normalize
import scprep.utils


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Variance‑stabilising Anscombe transform for Poisson data.
    y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform_exact(
    transformed: np.ndarray,
    n_iter: int = 5,
) -> np.ndarray:
    """
    Unbiased inverse of the Anscombe transform using a few Newton‑Raphson steps.
    The classic analytic inverse ( (y/2)**2 - 3/8 ) is biased for low counts.
    """
    # start from the analytic inverse, clipped at zero
    x = np.maximum((transformed / 2.0) ** 2 - 3.0 / 8.0, 0.0)

    for _ in range(n_iter):
        # avoid evaluating sqrt of negative numbers
        sqrt_term = np.sqrt(x + 3.0 / 8.0)
        # residual of the forward transform
        resid = 2.0 * sqrt_term - transformed
        # derivative of the forward transform w.r.t. x is 1 / sqrt_term
        # Newton update: x_new = x - resid / (1/sqrt_term) = x - resid * sqrt_term
        x -= resid * sqrt_term
        # enforce non‑negativity after each iteration
        x = np.maximum(x, 0.0)

    return x


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """
    Apply the diffusion operator `diff_op` exactly `t` times.
    Works for both dense and sparse `diff_op`.
    """
    if t <= 0:
        return data

    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


def magic_denoise(
    X,
    *,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    mix_alpha: float = 0.0,
    small_threshold: float = 0.2,
    gene_scaling: bool = True,
    gene_scale_clip: tuple[float, float] = (0.1, 10.0),
    exact_inverse_iters: int = 5,
    diff_on_raw: bool = True,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix with a diffusion‑based pipeline
    (MAGIC) and a handful of precision‑enhancing tweaks.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, verbose :
        Same meaning as in the original MAGIC implementation.
    mix_alpha : float in [0, 1] (default 0.0)
        Weight of the original raw counts in the final blend.
        ``0`` → pure diffusion; small values can reduce over‑smoothing.
    small_threshold : float (default 0.2)
        After the inverse‑Anscombe step every entry `< small_threshold`
        is forced to zero – helpful for the Poisson loss.
    gene_scaling : bool (default True)
        Rescale each gene post‑diffusion to match its original column‑sum.
    gene_scale_clip : tuple(lower, upper) (default (0.1, 10.0))
        Clip extreme gene‑wise scaling factors; prevents a few genes from
        blowing up the MSE.
    exact_inverse_iters : int (default 5)
        Number of Newton iterations for the unbiased inverse Anscombe.
    diff_on_raw : bool (default True)
        If True, the diffusion operator is applied directly to the
        library‑size‑normalised VST matrix (``X_norm``).  If False, it
        follows the original MAGIC path (diffuse the whitened
        representation and then invert the whitening).
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Floating‑point matrix that can be used directly by the provided
        evaluation functions.
    """
    # ------------------------------------------------------------------
    # 1) Convert to a dense float64 array (required for the VST step)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform (Anscombe) + library‑size norm
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)

    # Normalise each cell to have unit sum (this is the space that will be
    # used for the diffusion graph).  We keep the original VST library sizes
    # for later restoration.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # libsize is a 1‑D array, length = n_cells

    # ------------------------------------------------------------------
    # 3) Build the affinity graph (core of MAGIC)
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

    # ------------------------------------------------------------------
    # 4) Choose the matrix that diffusion will act on
    # ------------------------------------------------------------------
    if diff_on_raw:
        # Diffuse the *actual* normalised VST matrix.
        data_for_diff = X_norm
    else:
        # Follow the original MAGIG route (diffuse the whitened data).
        if getattr(graph, "solver", "approximate") == "approximate":
            data_for_diff = graph.data_nu
        else:
            data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5) Diffuse
    # ------------------------------------------------------------------
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # If we diffused the whitening representation we must invert the transform.
    if not diff_on_raw and getattr(graph, "solver", "approximate") == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------
    # 6) Undo library‑size normalisation (back to the VST scale)
    # ------------------------------------------------------------------
    # At this point each row of ``diffused`` still sums to 1, because
    # ``diff_op`` is row‑stochastic.
    diffused_vst = diffused * libsize[:, None]  # broadcast the per‑cell VST sum

    # ------------------------------------------------------------------
    # 7) Inverse Anscombe (unbiased)
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform_exact(
        diffused_vst, n_iter=exact_inverse_iters
    )

    # ------------------------------------------------------------------
    # 8) Optional gene‑wise marginal scaling (with clipping)
    # ------------------------------------------------------------------
    if gene_scaling:
        orig_gene_sum = X_arr.sum(axis=0)          # raw counts per gene
        imputed_gene_sum = imputed_norm.sum(axis=0)

        # Avoid division by zero – genes with an (almost) zero imputed sum are left unchanged
        gene_scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        mask = imputed_gene_sum > 1e-12
        raw_scale = np.empty_like(gene_scale)
        raw_scale[mask] = orig_gene_sum[mask] / imputed_gene_sum[mask]
        # Clip extreme factors – this stabilises the MSE
        lower, upper = gene_scale_clip
        raw_scale = np.clip(raw_scale, lower, upper)
        gene_scale[mask] = raw_scale[mask]

        # Apply scaling (broadcast across cells)
        imputed_norm = imputed_norm * gene_scale

    # ------------------------------------------------------------------
    # 9) Re‑normalise each cell to its original raw library size
    # ------------------------------------------------------------------
    orig_cell_sum = X_arr.sum(axis=1)               # raw counts per cell
    cur_cell_sum = imputed_norm.sum(axis=1)

    cell_scale = np.ones_like(orig_cell_sum, dtype=np.float64)
    cell_mask = cur_cell_sum > 0
    cell_scale[cell_mask] = orig_cell_sum[cell_mask] / cur_cell_sum[cell_mask]

    imputed_norm = imputed_norm * cell_scale[:, None]

    # ------------------------------------------------------------------
    # 10) Optional mixing with the raw counts (tiny bias‑variance trade‑off)
    # ------------------------------------------------------------------
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed_norm = (1.0 - mix_alpha) * imputed_norm + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 11) Hard‑threshold very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed_norm[imputed_norm < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 12) Final safety – non‑negative, correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed_norm, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
