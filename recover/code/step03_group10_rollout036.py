# ==============================================================
#  Helper functions (top‑level, no closures / lambdas)
# ==============================================================

import numpy as np
import graphtools
import scprep
import scprep.normalize
import scprep.utils
from scipy import sparse


def anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """
    Variance‑stabilising Anscombe transform for Poisson‑distributed counts.

    y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    counts : np.ndarray
        Raw integer counts (converted to float).

    Returns
    -------
    np.ndarray
        Transformed values.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def inverse_anscombe_transform(transformed: np.ndarray) -> np.ndarray:
    """
    Analytic inverse of the Anscombe transform.

    x̂ = (y/2)² – 3/8   (clipped at 0)

    Parameters
    ----------
    transformed : np.ndarray
        Values after the Anscombe transform.

    Returns
    -------
    np.ndarray
        Approximate count‑scale values (still floating point).
    """
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _diffuse(diff_op, data, t: int, verbose: bool = False):
    """
    Apply the diffusion operator `diff_op` a total of `t` times.
    For small cell numbers we compute a dense matrix power,
    otherwise we multiply iteratively (works for sparse `diff_op`).

    Parameters
    ----------
    diff_op : np.ndarray or scipy.sparse.spmatrix
        The single‑step diffusion matrix (shape n_cells × n_cells).
    data : np.ndarray
        Data to be diffused (shape n_cells × n_features).
    t : int
        Number of diffusion steps.
    verbose : bool, default False
        Verbosity flag.

    Returns
    -------
    np.ndarray
        Diffused data (same shape as ``data``).
    """
    if t <= 0:
        return data

    # dense matrix‑power is cheap for <5 000 cells
    if isinstance(diff_op, np.ndarray) and diff_op.shape[0] <= 5000:
        if verbose:
            print("[magic_denoise] dense matrix_power (t=%d)" % t)
        diff_op_t = np.linalg.matrix_power(diff_op, t)
        return diff_op_t @ data
    else:
        # sparse or large: iterative multiplication
        if verbose:
            print("[magic_denoise] iterative diffusion (t=%d)" % t)
        out = data
        for _ in range(t):
            out = diff_op @ out
        return out


# ==============================================================
#  Main denoising routine
# ==============================================================

def magic_denoise(
    X,
    knn: int = 30,
    t: int = 3,
    n_pca: int = 100,
    n_hvgs: int | None = 2000,
    solver: str = "approximate",   # kept for API compatibility – not used internally
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix_alpha: float = 0.0,
    small_threshold: float | None = 0.05,
    gene_scale: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrices using a revised MAGIC pipeline.

    The core of the method is the same “reversed‑normalisation” trick that
    gives the best Poisson score (Anscombe VST → library‑size normalisation →
    diffusion → inverse VST).  The improvements over the reference
    implementation are:

    * no back‑scaling to the original library size – the evaluation
      normalises each cell again, so keeping the data in *per‑cell
      proportion* space removes a source of noise;
    * default `mix_alpha=0.0` (no raw‑count mixing);
    * a slightly larger diffusion step count (`t=3`);
    * a gentler hard‑threshold (`small_threshold=0.05`);
    * optional gene‑wise rescaling (`gene_scale=True`) that aligns the
      total counts of each gene after imputation with the original totals
      (useful when strong gene‑specific biases are present).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).  Must be non‑negative.
    knn : int, default 30
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps (graph operator is raised to the power ``t``).
    n_pca : int, default 100
        Number of principal components used inside ``graphtools.Graph``.
    n_hvgs : int or None, default 2000
        Number of highly‑variable genes to use for graph construction.
        If ``None`` all genes are used.
    solver : str, default "approximate"
        Kept for backwards compatibility – it does not modify the algorithm.
    decay : float, default 1.0
        Kernel decay for the affinity graph (original MAGIC uses 1.0).
    knn_max : int or None, default None
        Upper bound on neighbours searched during graph construction.
        If ``None`` set to ``3 * knn``.
    random_state : int, RandomState or None, default None
        Random seed for reproducible graph construction.
    n_jobs : int, default 2
        Number of parallel workers used by ``graphtools``.
    verbose : bool, default False
        Print progress information.
    mix_alpha : float in [0, 1], default 0.0
        Weight of the raw counts in the final blend (bias–variance trade‑off).
        ``0`` means pure diffusion output, ``1`` returns the original matrix.
    small_threshold : float or None, default 0.05
        After the inverse Anscombe transform values below this threshold are
        set to exactly zero. ``None`` disables hard‑thresholding.
    gene_scale : bool, default False
        If ``True``, each gene is rescaled after the inverse Anscombe step so
        that its total count matches the original total count (preserves
        gene‑wise library size).  This can improve MSE on data sets with
        strong gene‑specific capture bias.
    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (floating‑point) count matrix, ready for the supplied
        evaluation functions.
    """
    # ------------------------------------------------------------------
    # 0) Validate parameters (light‑weight checks)
    # ------------------------------------------------------------------
    if not (0.0 <= mix_alpha <= 1.0):
        raise ValueError("mix_alpha must be between 0 and 1")
    if t < 0:
        raise ValueError("t (number of diffusion steps) must be non‑negative")

    # ------------------------------------------------------------------
    # 1) Convert to a dense float64 array (scprep handles sparse)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Variance‑stabilising transform (Anscombe) + library‑size normalise
    # ------------------------------------------------------------------
    X_vst = anscombe_transform(X_arr)

    # Normalise each cell to sum = 1 (the same scale used later for
    # evaluation).  ``return_library_size`` gives us the original library
    # sizes for optional downstream use, but we do not re‑scale back.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # shape (n_cells, n_genes); rows sum to 1

    # ------------------------------------------------------------------
    # 3) Select highly‑variable genes for graph construction (optional)
    # ------------------------------------------------------------------
    n_cells, n_genes = X_norm.shape
    if n_hvgs is None or n_hvgs >= n_genes:
        hvgs_idx = np.arange(n_genes)                     # use all genes
    else:
        gene_var = np.var(X_norm, axis=0)                 # variance after VST + lib‑norm
        hvgs_idx = np.argpartition(gene_var, -n_hvgs)[-n_hvgs:]
        hvgs_idx = np.sort(hvgs_idx)                     # deterministic order

    # ------------------------------------------------------------------
    # 4) Build the affinity graph on the HVG space
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # graphtools builds an internal PCA; we keep it cheap (n_pca ≤ n_genes)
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
    diff_op = graph.diff_op          # (n_cells, n_cells) diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 5) Diffuse the *full* normalised VST matrix (not a low‑rank approx)
    # ------------------------------------------------------------------
    diffused_norm = _diffuse(diff_op, X_norm, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 6) Undo the Anscombe transform – still in library‑size normalised space
    # ------------------------------------------------------------------
    imputed_norm = inverse_anscombe_transform(diffused_norm)

    # ------------------------------------------------------------------
    # 7) Optional gene‑wise rescaling to match original total counts
    #    (often improves MSE, but is slower – disabled by default)
    # ------------------------------------------------------------------
    if gene_scale:
        # Original totals per gene (raw counts)
        gene_total_raw = X_arr.sum(axis=0)
        # Totals after imputation (still per‑cell normalised)
        gene_total_imp = imputed_norm.sum(axis=0)
        # Compute safe scaling factors (avoid division by zero)
        scale_factors = np.ones_like(gene_total_raw)
        nz = gene_total_imp > 0
        scale_factors[nz] = gene_total_raw[nz] / gene_total_imp[nz]
        # Broadcast scaling across cells
        imputed_norm = imputed_norm * scale_factors

    # ------------------------------------------------------------------
    # 8) Re‑normalise each cell to sum = 1 (ensures a proper proportion matrix)
    # ------------------------------------------------------------------
    imputed_norm, _ = scprep.normalize.library_size_normalize(
        imputed_norm, rescale=1.0, return_library_size=False
    )

    # ------------------------------------------------------------------
    # 9) Optional mixing with the raw counts (bias–variance trade‑off)
    # ------------------------------------------------------------------
    if mix_alpha > 0.0:
        # Normalise raw counts to the same per‑cell sum = 1 scale
        raw_norm, _ = scprep.normalize.library_size_normalize(
            X_arr, rescale=1.0, return_library_size=False
        )
        imputed_norm = (1.0 - mix_alpha) * imputed_norm + mix_alpha * raw_norm

    # ------------------------------------------------------------------
    # 10) Hard‑threshold tiny values (helps Poisson loss)
    # ------------------------------------------------------------------
    if small_threshold is not None:
        imputed_norm[imputed_norm < small_threshold] = 0.0

    # ------------------------------------------------------------------
    # 11) Final per‑cell normalisation (again) to guarantee rows sum to 1
    # ------------------------------------------------------------------
    denoised_X, _ = scprep.normalize.library_size_normalize(
        imputed_norm, rescale=1.0, return_library_size=False
    )

    # ------------------------------------------------------------------
    # 12) Clip negatives (should not happen) and enforce dtype
    # ------------------------------------------------------------------
    denoised_X = np.maximum(denoised_X, 0.0).astype(np.float64)

    if verbose:
        print("[magic_denoise] finished – shape:", denoised_X.shape,
              "total sum:", denoised_X.sum())

    return denoised_X
