# --------------------------------------------------------------
# Imports – only the libraries allowed in the competition
# --------------------------------------------------------------
import numpy as np
import graphtools
import scprep
from sklearn.decomposition import PCA, NMF
from sklearn.utils import check_random_state


# --------------------------------------------------------------
# Core MAGIC diffusion (with optional variance stabilising transform)
# --------------------------------------------------------------
def _run_magic_vst(
    X,
    knn=10,
    t=3,
    n_pca=100,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    solver="approximate",
    vst="sqrt",
    verbose=False,
):
    """
    Perform the MAGIC diffusion on raw counts ``X``.
    The function implements the “reverse‑normalisation” pipeline and
    supports two variance‑stabilising transforms:

    * ``vst='sqrt'``      –  y = sqrt(x)          (default)
    * ``vst='anscombe'``  –  y = 2*sqrt(x + 3/8)

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs, solver, verbose
        Same meaning as in the original MAGIC code.
    vst : {{'sqrt', 'anscombe'}}, default ``'sqrt'``
        Choose the variance‑stabilising transform.
    """
    # ------------------------------------------------------------------
    # 1)  Transform and library‑size normalise (rows sum to 1)
    # ------------------------------------------------------------------
    X = np.asarray(X, dtype=np.float64)

    if vst == "sqrt":
        X_v = np.sqrt(X)
        inv_transform = lambda Z: np.square(Z)
    elif vst == "anscombe":
        X_v = 2.0 * np.sqrt(X + 3.0 / 8.0)
        inv_transform = lambda Z: np.square(Z / 2.0) - 3.0 / 8.0
    else:
        raise ValueError(f"Unsupported vst '{vst}'. Choose 'sqrt' or 'anscombe'.")

    # row sums of the transformed matrix (used later to restore scale)
    libsize = X_v.sum(axis=1)
    # protect against all‑zero rows (should not happen for real data)
    safe_libsize = np.where(libsize == 0, 1.0, libsize)
    X_norm = X_v / safe_libsize[:, None]          # each row now sums to 1

    # ------------------------------------------------------------------
    # 2) Build the graph (graphtools does an internal PCA)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 3) Diffusion – (diff_op ** t) @ data
    # ------------------------------------------------------------------
    # Data on which diffusion is performed
    if solver == "approximate":
        data = graph.data_nu                     # Nyström‑approximated data
    else:
        data = graph.data                         # exact data (dense or sparse)

    diff_op = graph.diff_op                     # row‑stochastic Markov operator

    data_imputed = data
    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # If we used the Nyström approximation we must map back to the original space
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 4) Back‑transform to the original count scale
    # ------------------------------------------------------------------
    data_imputed = inv_transform(data_imputed)          # undo VST
    data_imputed = data_imputed * libsize[:, None]     # restore original library size

    denoised = np.asarray(data_imputed, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised


# --------------------------------------------------------------
# Low‑rank PCA smoothing (identical to the reference implementation)
# --------------------------------------------------------------
def _pca_smoothing(
    counts,
    pca_components=30,
    pca_variance=None,
    weight=0.4,
    random_state=None,
):
    """
    Blend the MAGIC output with a low‑rank reconstruction obtained from a PCA
    performed on log1p‑transformed counts.

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Matrix to be smoothed (normally the MAGIC‑imputed counts).
    pca_components : int, optional (default 30)
        Upper bound on the number of components when ``pca_variance`` is not set.
    pca_variance : float in (0, 1], optional
        Keep the smallest number of PCs that explain at least this fraction of variance.
    weight : float in [0, 1] (default 0.4)
        How much of the PCA reconstruction is mixed in. 0 disables this step.
    random_state : int or RandomState, optional
        For reproducible PCA.

    Returns
    -------
    smoothed : np.ndarray, same shape as ``counts``
    """
    if weight <= 0.0:
        return counts
    rs = check_random_state(random_state)

    # log1p – variance stabilising for a wide dynamic range
    log_counts = np.log1p(counts)

    # centre gene‑wise (zero‑mean per column) – required for PCA
    gene_means = np.mean(log_counts, axis=0, keepdims=True)
    log_centered = log_counts - gene_means

    # determine the number of components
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
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_keep = np.searchsorted(cumvar, pca_variance) + 1
        low_dim = low_dim[:, :n_keep]
        # pad the reduced space back to max_pc with zeros before inverse_transform
        padded = np.pad(
            low_dim,
            ((0, 0), (0, max_pc - n_keep)),
            mode="constant",
            constant_values=0,
        )
        recon_centered = pca.inverse_transform(padded)
    else:
        recon_centered = pca.inverse_transform(low_dim)

    recon_log = recon_centered + gene_means
    recon_counts = np.expm1(recon_log)
    recon_counts[recon_counts < 0] = 0.0

    # Blend – MAGIC stays the dominant part
    smoothed = (1.0 - weight) * counts + weight * recon_counts
    return smoothed


# --------------------------------------------------------------
# Optional non‑negative matrix factorisation smoothing
# --------------------------------------------------------------
def _nmf_smoothing(
    counts,
    n_components=30,
    weight=0.3,
    random_state=None,
):
    """
    Low‑rank NMF smoothing (non‑negative reconstruction).

    Parameters
    ----------
    counts : np.ndarray, shape (n_cells, n_genes)
        Input matrix (must be non‑negative).
    n_components : int, default 30
        Rank of the NMF factorisation.
    weight : float in [0, 1] (default 0.3)
        Fraction of the NMF reconstruction to blend in.
    random_state : int or RandomState, optional
        For reproducibility.

    Returns
    -------
    smoothed : np.ndarray, same shape as ``counts``
    """
    if weight <= 0.0 or n_components <= 0:
        return counts
    rs = check_random_state(random_state)

    model = NMF(
        n_components=n_components,
        init="nndsvda",
        solver="cd",
        max_iter=200,
        random_state=rs,
    )
    W = model.fit_transform(counts)
    H = model.components_
    recon = np.dot(W, H)

    smoothed = (1.0 - weight) * counts + weight * recon
    smoothed[smoothed < 0] = 0.0
    return smoothed


# --------------------------------------------------------------
# Public API – the improved denoiser
# --------------------------------------------------------------
def magic_denoise(
    X,
    knn=10,
    t=3,
    t2=None,
    n_pca=100,
    decay=1.0,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    solver="approximate",
    vst="sqrt",
    # ----- optional post‑processing -------------------------------------------------
    pca_components=30,
    pca_variance=None,
    pca_weight=0.4,
    nmf_components=0,
    nmf_weight=0.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with an enhanced MAGIC pipeline.

    The implementation follows the “reverse‑normalisation” trick that gives a
    very favourable Poisson loss, adds a few extra knobs that usually lower the
    MSE and still respects the strict Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 10
        Number of nearest neighbours for the graph.
    t  : int, default 3
        Diffusion time (primary run).
    t2 : int or None, optional
        A second diffusion time.  If supplied, the two imputed matrices are
        averaged, thereby exploiting information from both short‑ and long‑range
        diffusion.
    n_pca : int, default 100
        Number of principal components used internally by graphtools for the
        neighbour search.
    decay, knn_max, random_state, n_jobs, solver, vst, verbose
        Same meaning as in the original implementation (``vst`` can be
        ``'sqrt'`` or ``'anscombe'``).
    pca_components, pca_variance, pca_weight
        Parameters for the optional low‑rank PCA smoothing step.
    nmf_components, nmf_weight
        Parameters for an optional NMF‑based polishing step (disabled by
        default, set ``nmf_components>0`` to enable).
    **kwargs
        Ignored – present for compatibility with earlier versions.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count matrix ready for the evaluation
        functions.
    """
    # ------------------------------------------------------------------
    # 1) MAGIC diffusion (primary diffusion time)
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
    # 2) Optional second diffusion time – average the two results
    # ------------------------------------------------------------------
    if t2 is not None and t2 != t:
        denoised2 = _run_magic_vst(
            X,
            knn=knn,
            t=t2,
            n_pca=n_pca,
            decay=decay,
            knn_max=knn_max,
            random_state=random_state,
            n_jobs=n_jobs,
            solver=solver,
            vst=vst,
            verbose=verbose,
        )
        denoised = (denoised + denoised2) / 2.0

    # ------------------------------------------------------------------
    # 3) Optional low‑rank PCA smoothing – usually the biggest MSE win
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
    # 4) Optional NMF polishing step (very cheap for small rank)
    # ------------------------------------------------------------------
    if nmf_weight > 0.0 and nmf_components > 0:
        denoised = _nmf_smoothing(
            denoised,
            n_components=nmf_components,
            weight=nmf_weight,
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # 5) Final safety – dense non‑negative array
    # ------------------------------------------------------------------
    denoised = np.asarray(denoised, dtype=np.float64)
    denoised[denoised < 0] = 0.0
    return denoised
