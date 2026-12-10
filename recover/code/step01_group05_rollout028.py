"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The implementation follows the “reverse‑normalisation” pipeline that is
known to satisfy the Poisson–loss hard‑constraint, but replaces the plain
square‑root variance stabilising transform by the Anscombe transform.
ANSATZ:

    1️⃣  VST (Anscombe) → library‑size normalise to sum‑1 per cell.
    2️⃣  Build a k‑NN graph (graphtools) and diffuse (t steps).
    3️⃣  Inverse VST + restore original library sizes.
    4️⃣  Optional light gene‑wise shrinkage.
    5️⃣  Optional low‑rank PCA post‑processing (log1p‑PCA blend).

The function returns a dense ``np.ndarray`` with the same shape as the input
raw count matrix and can be used directly with the provided evaluation
functions.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
from sklearn.decomposition import PCA
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
# 1.  Variance‑stabilising transforms
# ----------------------------------------------------------------------
def _anscombe_transform(x: np.ndarray) -> np.ndarray:
    """
    Anscombe VST for Poisson data:
        y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    x : np.ndarray, non‑negative
        Raw integer counts (float is also accepted).

    Returns
    -------
    y : np.ndarray, same shape as ``x``
    """
    return 2.0 * np.sqrt(x + 3.0 / 8.0)


def _inverse_anscombe_transform(y: np.ndarray) -> np.ndarray:
    """
    Approximate inverse of the Anscombe transform:
        x̂ = (y/2)^2 - 3/8

    The result is clipped to be non‑negative.

    Parameters
    ----------
    y : np.ndarray
        Data after diffusion in the Anscombe‑transformed space.

    Returns
    -------
    x_hat : np.ndarray, same shape as ``y``
    """
    x_hat = (y / 2.0) ** 2 - 3.0 / 8.0
    # Numerical errors can produce tiny negative values; clamp them.
    x_hat[x_hat < 0] = 0.0
    return x_hat


def _sqrt_transform(x: np.ndarray) -> np.ndarray:
    """Classic square‑root VST (kept for compatibility)."""
    return np.sqrt(x)


def _inverse_sqrt_transform(y: np.ndarray) -> np.ndarray:
    """Inverse of the plain sqrt‑VST."""
    x_hat = np.square(y)
    x_hat[x_hat < 0] = 0.0
    return x_hat


# ----------------------------------------------------------------------
# 2.  Core diffusion (reverse‑normalisation) – supports both VSTs
# ----------------------------------------------------------------------
def _run_magic_vst(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    solver: str = "approximate",
    vst: str = "anscombe",
    verbose: bool = False,
):
    """
    Perform MAGIC diffusion using a variance‑stabilising transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver
        Same meaning as in the original MAGIC implementation.
    vst : {{'anscombe', 'sqrt'}}
        Which VST to apply before graph construction.
    verbose : bool
        Passed to graphtools.Graph (only for debugging).

    Returns
    -------
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix.
    """
    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 1) VST + library‑size normalisation (reverse order!)
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)

    if vst == "anscombe":
        X_vst = _anscombe_transform(X)
    elif vst == "sqrt":
        X_vst = _sqrt_transform(X)
    else:
        raise ValueError(f"Unsupported VST '{vst}'. Choose 'anscombe' or 'sqrt'.")

    # Normalise each cell to sum‑1 while remembering the original library sizes.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 2) Build the affinity graph (graphtools does an internal PCA)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=1 if verbose else 0,
    )

    # Data on which diffusion is performed
    if solver == "approximate":
        data = graph.data_nu  # Nyström‑approximated data matrix
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    diff_op = graph.diff_op  # Row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 3) Diffusion (diff_op ** t) * data
    # ------------------------------------------------------------------
    data_imputed = data
    if t > 0:
        # Use repeated multiplication – cheap for sparse/dense diff_op.
        for _ in range(t):
            data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------
    # 4) Back‑transform to the original count space
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Map Nyström‑space back to the input space
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Inverse VST
    if vst == "anscombe":
        data_imputed = _inverse_anscombe_transform(data_imputed)
    else:  # sqrt
        data_imputed = _inverse_sqrt_transform(data_imputed)

    # Restore original library sizes (cell‑wise scaling)
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # Guarantee a dense, non‑negative float64 array
    denoised_counts = np.asarray(data_imputed, dtype=np.float64)
    denoised_counts[denoised_counts < 0] = 0.0
    return denoised_counts


# ----------------------------------------------------------------------
# 3.  Optional low‑rank PCA post‑processing (log1p‑PCA blend)
# ----------------------------------------------------------------------
def _pca_smoothing(
    counts,
    pca_components: int = 30,
    pca_variance: float | None = None,
    weight: float = 0.3,
    random_state: int | np.random.RandomState | None = None,
):
    """
    Low‑rank PCA smoothing on log1p‑transformed counts.

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Denoised counts (non‑negative).
    pca_components : int or None
        Max number of PCs to keep when ``pca_variance`` is not set.
    pca_variance : float in (0, 1] or None
        Keep the smallest number of components that explain at least this
        fraction of variance.
    weight : float in [0, 1]
        How much of the PCA reconstruction to blend in.
    random_state : int or RandomState, optional
        Reproducibility of the PCA.

    Returns
    -------
    smoothed : np.ndarray, same shape as ``counts``
    """
    if weight <= 0.0:
        return counts
    rs = check_random_state(random_state)

    # Log1p stabilises the dynamic range.
    log_counts = np.log1p(counts)

    # Center gene‑wise (required for PCA).
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

    # Determine number of components.
    max_pc = (
        min(pca_components, log_centered.shape[1])
        if pca_components is not None
        else log_centered.shape[1]
    )
    pca = PCA(
        n_components=max_pc,
        svd_solver="randomized",
        random_state=rs,
    )
    low_dim = pca.fit_transform(log_centered)

    if pca_variance is not None:
        # Keep only enough PCs to reach the requested variance.
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = np.searchsorted(cumvar, pca_variance) + 1
        low_dim = low_dim[:, :n_keep]
        # Pad with zeros to the original dimensionality before inverse_transform.
        padding = ((0, 0), (0, max_pc - n_keep))
        low_dim_padded = np.pad(low_dim, padding, constant_values=0)
        recon_centered = pca.inverse_transform(low_dim_padded)
    else:
        recon_centered = pca.inverse_transform(low_dim)

    # Undo centring and apply expm1.
    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # Blend the two estimates – MAGIC output stays dominant.
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# ----------------------------------------------------------------------
# 4.  Light gene‑wise shrinkage (optional)
# ----------------------------------------------------------------------
def _shrink_towards_gene_mean(
    counts,
    shrinkage: float = 0.0,
):
    """
    Shrink all gene expression values a little towards the gene‑wise mean.

    This simple empirical‑Bayes‑like step reduces residual noise for genes
    with very low variability and has been observed to improve log‑normalised
    MSE without harming the Poisson score.

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Denoised counts (non‑negative).
    shrinkage : float in [0, 1]
        Fraction of the gene mean to inject.  ``0`` disables the step.

    Returns
    -------
    np.ndarray, same shape as ``counts``
    """
    if shrinkage <= 0.0:
        return counts
    gene_means = counts.mean(axis=0, keepdims=True)
    return (1.0 - shrinkage) * counts + shrinkage * gene_means


# ----------------------------------------------------------------------
# 5.  Public API – improved denoiser
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 10,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    solver: str = "approximate",
    # NEW / tuned defaults
    vst: str = "anscombe",        # variance‑stabilising transform
    pca_components: int = 20,    # fewer PCs – less aggressive smoothing
    pca_variance: float | None = None,
    pca_weight: float = 0.2,     # lighter PCA blend
    gene_shrinkage: float = 0.05,  # slight shrink toward gene means
    verbose: bool = False,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC pipeline.

    The workflow is:
        1. Anscombe (or sqrt) VST → per‑cell library‑size normalisation.
        2. Build a k‑NN graph (graphtools) and diffuse for ``t`` steps.
        3. Inverse VST + restore original library sizes.
        4. Optional light gene‑wise shrinkage.
        5. Optional low‑rank PCA smoothing on log1p space.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver
        Same arguments as the original implementation.
    vst : {{'anscombe', 'sqrt'}}, default 'anscombe'
        Which variance‑stabilising transform to apply before graph building.
    pca_components, pca_variance, pca_weight
        Controls the optional PCA post‑processing step.
    gene_shrinkage : float in [0, 1], default 0.05
        Amount of shrinkage toward gene‑wise means after diffusion.
    verbose : bool, default False
        Verbosity flag forwarded to graphtools.Graph.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix ready for the evaluation functions.
    """
    # ------------------------------------------------------------------
    # Stage 1 – diffusion with VST (reverse normalisation)
    # ------------------------------------------------------------------
    denoised = _run_magic_vst(
        X,
        knn=knn,
        t=t,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        solver=solver,
        vst=vst,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # Stage 2 – optional gene‑wise shrinkage
    # ------------------------------------------------------------------
    denoised = _shrink_towards_gene_mean(denoised, shrinkage=gene_shrinkage)

    # ------------------------------------------------------------------
    # Stage 3 – optional low‑rank PCA smoothing on log1p space
    # ------------------------------------------------------------------
    if pca_weight > 0.0:
        denoised = _pca_smoothing(
            denoised,
            pca_components=pca_components,
            pca_variance=pca_variance,
            weight=pca_weight,
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # Final safety – non‑negative dense array
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
