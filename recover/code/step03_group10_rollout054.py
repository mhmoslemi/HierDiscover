# =============================================================================
#  Imports – kept at module level (no I/O)
# =============================================================================
import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse


# =============================================================================
#  Helper functions (top‑level, no closures)
# =============================================================================
def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Variance‑stabilising Anscombe transform for Poisson‑distributed counts.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (will be cast to float).

    Returns
    -------
    np.ndarray
        Transformed values (same shape, float32).
    """
    # cast to float32 to keep memory low
    counts = counts.astype(np.float32, copy=False)
    return 2.0 * np.sqrt(counts + 3.0 / 8.0).astype(np.float32, copy=False)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    **Unbiased** inverse of the Anscombe transform.

    The textbook inverse ``(y/2)² – 3/8`` under‑estimates the true count.
    A simple unbiased correction is ``(y/2)² – 1/8`` (see
    Mäkitalo & Foi, IEEE TIP 2011).

    Parameters
    ----------
    transformed : np.ndarray
        Values after the Anscombe transform (float).

    Returns
    -------
    np.ndarray
        Approximate count‑scale values, clipped at 0.
    """
    inv = (transformed / 2.0) ** 2 - 1.0 / 8.0
    # Numerical issues for very small y can make inv negative → clip
    return np.maximum(inv, 0.0).astype(np.float32, copy=False)


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """
    Apply the diffusion operator `diff_op` a total of `t` times.

    For < 5 000 cells we use a dense matrix power (fast).  Otherwise we
    multiply iteratively – this works for sparse diffusion operators as
    produced by :class:`graphtools.Graph`.

    Parameters
    ----------
    diff_op : np.ndarray or scipy.sparse.spmatrix
        The single‑step diffusion matrix (n_cells × n_cells).
    data : np.ndarray
        Data to be diffused (n_cells × n_features).
    t : int
        Number of diffusion steps (t ≥ 0).
    verbose : bool, default False
        If True, prints a short progress line.

    Returns
    -------
    np.ndarray
        Diffused data (same shape as ``data``).
    """
    if t <= 0:
        return data

    n = diff_op.shape[0]
    if isinstance(diff_op, np.ndarray) and n <= 5000:
        if verbose:
            print(f"[magic_denoise] dense matrix_power (t={t})")
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        if verbose:
            print(f"[magic_denoise] iterative diffusion (t={t})")
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


# =============================================================================
#  Main denoising routine
# =============================================================================
def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 50,
    n_hvgs: int | None = 2000,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.02,
    small_threshold: float | None = 0.5,
    weight_beta: float = 0.5,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts using a diffusion‑based (MAGIC) pipeline
    with a few extra tricks that improve log‑MSE while keeping the
    Poisson‑loss constraint satisfied.

    The pipeline follows the “reversed‑normalisation” recipe that works
    best for Poisson NLL:

    1.  Anscombe variance‑stabilising transform.
    2.  Library‑size normalisation to a *unit* sum.
    3.  Build a k‑NN graph on highly‑variable genes.
    4.  Diffuse the *full* normalised matrix.
    5.  (Optional) gene‑wise weighting of the diffused vs. raw matrix.
    6.  Unbiased inverse Anscombe transform.
    7.  Restore the original library size (in the VST space).
    8.  Light blending with the raw counts (``mix_alpha``).
    9.  Hard‑threshold tiny values (``small_threshold``).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).  It is NOT
        pre‑normalised.
    knn : int, default 30
        Number of neighbours for the affinity graph.
    t : int, default 2
        Diffusion steps (power of the diffusion operator).
    n_pca : int, default 50
        Number of principal components used internally by ``graphtools``.
        Setting this to a modest value speeds up graph construction.
    n_hvgs : int or None, default 2000
        Number of highly‑variable genes to keep for graph building.
        ``None`` keeps all genes.
    decay : float, default 1.0
        Decay parameter for the kernel (identical to the original MAGIC).
    knn_max : int or None, default None
        Upper bound on the number of neighbours searched.
        If ``None`` it is set to ``3*knn``.
    random_state : int, RandomState or None, default None
        Seed for reproducible graph construction.
    n_jobs : int, default 2
        Number of parallel workers used by ``graphtools``.
    verbose : bool, default False
        Print progress information.
    mix_alpha : float in [0, 1], default 0.02
        Fraction of the *raw* counts blended into the final result.
        ``0`` → pure diffusion output; ``1`` → return the original matrix.
    small_threshold : float or None, default 0.5
        All values below this threshold are set to exactly zero after
        the inverse VST.  ``None`` disables the hard‑threshold.
    weight_beta : float, default 0.5
        Controls the sharpness of the gene‑wise diffusion weighting.
        The per‑gene weight is

        ``w = 0.5 + 0.5 * (var/var_max) ** weight_beta``

        where ``var`` is the variance of a gene after VST‑normalisation.
        Setting ``weight_beta`` to ``0`` disables the weighting (pure
        diffusion).
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix, ready for the
        ``evaluate_mse`` and ``evaluate_poisson`` functions.
    """
    # ------------------------------------------------------------------
    # 1) Convert input to a dense float32 array (scprep handles sparse)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform (Anscombe) + library‑size normalise
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)                     # shape (cells, genes)

    # Normalise each cell to sum = 1.0  (return the original sum for later)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # X_norm : float32, libsize : (n_cells,)

    n_cells, n_genes = X_norm.shape

    # ------------------------------------------------------------------
    # 3) Highly‑variable gene selection (used only for the graph)
    # ------------------------------------------------------------------
    if n_hvgs is None or n_hvgs >= n_genes:
        hvgs_idx = np.arange(n_genes)               # use everything
    else:
        gene_var = np.var(X_norm, axis=0)            # variance after VST & norm
        hvgs_idx = np.argpartition(gene_var, -n_hvgs)[-n_hvgs:]
        hvgs_idx = np.sort(hvgs_idx)                # deterministic ordering

    # ------------------------------------------------------------------
    # 4) Build the affinity graph on the HVG subset
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm[:, hvgs_idx],
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )
    diff_op = graph.diff_op          # (n_cells, n_cells) diffusion operator

    # ------------------------------------------------------------------
    # 5) Diffuse the *full* normalised VST matrix
    # ------------------------------------------------------------------
    diffused_norm = _diffuse(diff_op, X_norm, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 6) Gene‑wise weighting of diffusion vs. raw signal
    # ------------------------------------------------------------------
    if weight_beta is not None and weight_beta > 0.0:
        # variance already computed above – reuse it
        var_max = gene_var.max()
        if var_max > 0:
            # Scale variance to [0,1] and apply the beta exponent
            var_scaled = (gene_var / var_max) ** weight_beta
        else:
            var_scaled = np.zeros_like(gene_var)
        # final per‑gene weight between 0.5 (no diffusion) and 1.0 (full diffusion)
        w = 0.5 + 0.5 * var_scaled                     # shape (genes,)
        # Broadcast across cells
        diffused_norm = w * diffused_norm + (1.0 - w) * X_norm

    # ------------------------------------------------------------------
    # 7) Undo the Anscombe transform (still in library‑size normalised space)
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused_norm)

    # ------------------------------------------------------------------
    # 8) Restore each cell to its original library size (VST scale)
    # ------------------------------------------------------------------
    # libsize has shape (n_cells,) – multiply each row
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_norm, libsize, axis=0
    )

    # ------------------------------------------------------------------
    # 9) Optional mixing with the raw counts (bias–variance trade‑off)
    # ------------------------------------------------------------------
    if mix_alpha is not None and mix_alpha != 0.0:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------
    # 10) Hard‑threshold very small values (remove spurious noise)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 11) Final safety – non‑negative and correct dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(imputed, 0.0).astype(np.float32, copy=False)

    if verbose:
        print(f"[magic_denoise] finished – total sum = {denoised_X.sum():.2e}")

    return denoised_X
