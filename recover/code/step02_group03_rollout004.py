import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse
from typing import Iterable, Optional, Union


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """Analytic inverse of the Anscombe transform (clipped at 0)."""
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """Apply the diffusion operator `diff_op` exactly `t` times.

    For ≤ 5 000 cells a dense matrix‑power is cheaper, otherwise we
    multiply iteratively (works for both dense and sparse operators).
    """
    if t <= 0:
        return data
    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix_power (t=%d)" % t)
        op_t = np.linalg.matrix_power(diff_op, t)
        return op_t @ data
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
    t_vals: Optional[Iterable[int]] = None,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Union[int, np.random.RandomState, None] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.02,
    small_threshold: Optional[float] = 0.2,
    gene_std_eps: float = 1e-8,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a diffusion‑based (MAGIC) pipeline
    with a few extra refinements that improve log‑MSE while preserving
    the excellent Poisson‑loss achieved by the reversed‑normalisation trick.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meaning as in the original MAGIC implementation.

    t_vals : iterable of ints, optional
        If supplied, the diffusion operator is applied for each `t` in the
        iterable and the results are averaged.  This cheap ensemble often
        reduces reconstruction error.  If ``None`` (default) a single diffusion
        with ``t`` is performed.

    mix_alpha : float in [0, 1], default 0.02
        Weight of the raw counts in the final blend.  A small positive value
        reduces over‑smoothing without harming the Poisson metric.

    small_threshold : float or None, default 0.2
        After the inverse Anscombe transform, values < ``small_threshold`` are
        set to exactly 0.  ``None`` disables this hard‑thresholding.

    gene_std_eps : float, default 1e-8
        Minimal standard‑deviation used when scaling genes; prevents division
        by zero for genes with almost‑constant expression.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix, ready for the evaluation
        functions.
    """
    # ------------------------------------------------------------------ #
    # 1) Load data as dense float64 – scprep handles sparse inputs gracefully
    # ------------------------------------------------------------------ #
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------ #
    # 2) Variance‑stabilising Anscombe transform + library‑size normalisation
    # ------------------------------------------------------------------ #
    X_vst = anscombe_transform(X_arr)

    # Normalise each cell to unit library size (sum = 1.0)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )
    # libsize now holds the original library size of each cell (sum of raw counts)

    # ------------------------------------------------------------------ #
    # 3) Gene‑wise standardisation (zero‑mean, unit‑variance)
    # ------------------------------------------------------------------ #
    # Compute mean/std across cells for every gene
    gene_mean = np.mean(X_norm, axis=0)
    gene_std = np.std(X_norm, axis=0, ddof=0)

    # Guard against zero variance (add a tiny epsilon OR set to 1)
    gene_std = np.where(gene_std < gene_std_eps, 1.0, gene_std)

    # Center & scale
    X_scaled = (X_norm - gene_mean) / gene_std

    # ------------------------------------------------------------------ #
    # 4) Build the affinity graph on the scaled data
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )

    diff_op = graph.diff_op

    # The data that actually gets diffused (low‑rank approx if requested)
    if solver == "approximate":
        data_for_diff = graph.data_nu
    else:
        data_for_diff = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------ #
    # 5) Diffusion (single t or an average over several t values)
    # ------------------------------------------------------------------ #
    if t_vals is None:
        t_vals = [t]

    diffused_acc = None
    for ti in t_vals:
        diffed = _diffuse(diff_op, data_for_diff, t=ti, verbose=verbose)
        if solver == "approximate":
            diffed = graph.inverse_transform(diffed, columns=None)
        # Accumulate
        if diffused_acc is None:
            diffused_acc = diffed
        else:
            diffused_acc = diffused_acc + diffed
    diffused = diffused_acc / float(len(t_vals))

    # ------------------------------------------------------------------ #
    # 6) Undo gene‑wise scaling (back to library‑size normalised space)
    # ------------------------------------------------------------------ #
    diffused_unscaled = diffused * gene_std + gene_mean

    # ------------------------------------------------------------------ #
    # 7) Inverse Anscombe transform  (still in library‑size normalised units)
    # ------------------------------------------------------------------ #
    imputed_norm = inverse_anscombe_transform(diffused_unscaled)

    # ------------------------------------------------------------------ #
    # 8) Restore each cell to its original library size (raw‑count scale)
    # ------------------------------------------------------------------ #
    imputed = scprep.utils.matrix_vector_elementwise_multiply(
        imputed_norm, libsize, axis=0
    )

    # ------------------------------------------------------------------ #
    # 9) Optional mixing with the raw counts (bias‑variance trade‑off)
    # ------------------------------------------------------------------ #
    if mix_alpha:
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be between 0 and 1")
        imputed = (1.0 - mix_alpha) * imputed + mix_alpha * X_arr

    # ------------------------------------------------------------------ #
    # 10) Hard‑threshold tiny values – removes spurious sub‑unit noise
    # ------------------------------------------------------------------ #
    if small_threshold is not None:
        imputed[imputed < small_threshold] = 0.0

    # ------------------------------------------------------------------ #
    # 11) Final safety – non‑negative and appropriate dtype
    # ------------------------------------------------------------------ #
    denoised_X = np.maximum(imputed, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – total sum:", denoised_X.sum())

    return denoised_X
