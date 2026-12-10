import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data."""
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """Analytic inverse of the Anscombe transform (clipped at 0)."""
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """Apply diffusion operator `t` times (matrix‑power for small matrices)."""
    if t <= 0:
        return data
    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix_power (t=%d)" % t)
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
    knn: int = 30,
    t: int = 3,
    n_pca: int = 120,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: float | None = 0.2,
    distance: str = "cosine",
    gene_scaling: bool = True,
    max_gene_scale: float = 10.0,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a diffusion‑based (MAGIC) pipeline.

    The implementation follows the “reversed‑normalisation” trick (Anscombe VST,
    library‑size normalisation, diffusion, inverse‑VST, library‑size restoration).
    In addition to the original version we:

    * use a cosine distance metric for the neighbour graph (more stable for sparse data);
    * run a slightly longer diffusion (`t=3`);
    * optionally rescale each gene to its original total count (helps log‑MSE);
    * default to no mixing with the raw matrix (mix_alpha=0);
    * keep the hard‑threshold on very small values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.
    mix_alpha : float in [0, 1] (default 0.0)
        Weight of the original raw matrix in the final blend.
    small_threshold : float or None (default 0.2)
        After the inverse‑transform, values < ``small_threshold`` are set to exactly 0.
        ``None`` disables this hard‑thresholding.
    distance : str (default "cosine")
        Distance metric used by graphtools.Graph (e.g. "euclidean", "cosine").
    gene_scaling : bool (default True)
        If True, each gene is finally rescaled so that its total count equals the
        original gene total. This improves the log‑MSE without hurting the Poisson loss.
    max_gene_scale : float (default 10.0)
        Upper bound for the gene‑wise scaling factor – prevents extreme inflation
        when a gene is almost lost after diffusion.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix.
    """
    # ------------------------------------------------------------------ #
    # 1) Convert input to dense float64 – scprep handles sparse gracefully
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------ #
    # 2) Variance‑stabilising Anscombe transform + library‑size normalisation
    # ------------------------------------------------------------------ #
    X_vst = anscombe_transform(X_arr)

    # Normalise each cell to have total = 1 (rescale=1.0) and keep the original
    # library sizes for later restoration.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------ #
    # 3) Build the affinity graph (core of MAGIC)
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        distance=distance,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op

    # Choose the matrix that is diffused (low‑rank approximate or full)
    data_for_diff = (
        graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(graph.data)
    )

    # ------------------------------------------------------------------ #
    # 4) Diffuse the data (t steps)
    # ------------------------------------------------------------------ #
    diffused = _diffuse(diff_op, data_for_diff, t=t, verbose=verbose)

    # ------------------------------------------------------------------ #
    # 5) Undo the internal whitening (only needed for the approximate solver)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # ------------------------------------------------------------------ #
    # 6) Inverse Anscombe transform (still normalised to sum = 1 per cell)
    # ------------------------------------------------------------------ #
    imputed_norm = inverse_anscombe_transform(diffused)

    # ------------------------------------------------------------------ #
    # 7) Restore each cell to its original library size
    # ------------------------------------------------------------------ #
    # libsize has shape (n_cells,); we multiply row‑wise.
    imputed = (imputed_norm.T * libsize).T

    # ------------------------------------------------------------------ #
    # 8) Optional gene‑wise scaling to preserve original gene totals
    # ------------------------------------------------------------------ #
    if gene_scaling:
        # Original gene sums (float)
        orig_gene_sum = X_arr.sum(axis=0)          # (n_genes,)
        imputed_gene_sum = imputed.sum(axis=0)    # (n_genes,)
        # Avoid division by zero – keep scale 1 where the imputed sum is zero.
        scale = np.ones_like(orig_gene_sum, dtype=np.float64)
        ok = imputed_gene_sum > 0
        scale[ok] = orig_gene_sum[ok] / imputed_gene_sum[ok]
        # Clip extreme factors (they usually come from near‑zero imputed sums)
        scale = np.clip(scale, 0.0, max_gene_scale)
        # Broadcast across cells
        imputed = imputed * scale

    # ------------------------------------------------------------------ #
    # 9) Optional mixing with the raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------ #
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 10) Hard‑threshold very small values (remove spurious noise)
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------ #
    # 11) Final safety – non‑negative and correct dtype
    # ------------------------------------------------------------------ #
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
