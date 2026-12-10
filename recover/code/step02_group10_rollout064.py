import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import scprep.utils as scp_utils
from typing import Optional, Tuple


def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform (√·). Works on dense & sparse."""
    if sp.issparse(X):
        X = X.copy()
        X.data = np.sqrt(X.data.astype(np.float64))
        return X
    return np.sqrt(X.astype(np.float64))


def _library_normalize(
    X: np.ndarray, rescale: float = 1.0, return_library_size: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalise each cell to the same library size (sum == `rescale`)."""
    return scprep.normalize.library_size_normalize(
        X, rescale=rescale, return_library_size=return_library_size
    )


def _robust_center_and_scale(
    X: np.ndarray,
    min_std: float = 1e-2,
    center: bool = True,
    scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Robust centering/scaling using median and MAD.
    Returns (X_centered_scaled, gene_center, gene_std).
    """
    if center:
        gene_center = np.median(X, axis=0)
    else:
        gene_center = np.zeros(X.shape[1], dtype=X.dtype)

    X_centered = X - gene_center

    if scale:
        # Median absolute deviation, scaled to be comparable to std.
        mad = np.median(np.abs(X_centered), axis=0)
        gene_std = mad * 1.4826  # approx. Gaussian std from MAD
        # Avoid division by tiny numbers.
        gene_std = np.where(gene_std < min_std, min_std, gene_std)
    else:
        gene_std = np.ones(X.shape[1], dtype=X.dtype)

    X_scaled = X_centered / gene_std
    return X_scaled, gene_center, gene_std


def _build_graph(
    X: np.ndarray,
    knn: int,
    decay: float,
    knn_max: Optional[int],
    n_pca: Optional[int],
    random_state,
    n_jobs: int,
    verbose: bool,
) -> graphtools.Graph:
    """
    Build a Graphtools affinity graph from (centered‑scaled) data.
    """
    if knn_max is None:
        knn_max = knn * 5

    # Skip PCA if data is already low‑dimensional.
    n_pca_use = None if (n_pca is not None and X.shape[1] <= n_pca) else n_pca

    if verbose:
        print(
            "[magic_denoise] Graph settings:",
            f"knn={knn}, knn_max={knn_max}, decay={decay}, n_pca={n_pca_use}",
        )

    graph = graphtools.Graph(
        X,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _diffuse(
    data,
    diff_op,
    t: int,
    solver: str,
    graph: graphtools.Graph,
    verbose: bool,
) -> np.ndarray:
    """
    Repeated diffusion using the Markov operator `diff_op`.
    For the Nyström (approximate) solver we need to project back
    with `graph.inverse_transform`.
    """
    X = scp_utils.toarray(data)  # dense for the dot‑product loop
    if verbose:
        print("[magic_denoise] Diffusing – steps:", t)
    for _ in range(t):
        X = diff_op.dot(X)
    if solver == "approximate":
        X = graph.inverse_transform(X)
    return X


def magic_denoise(
    X,
    knn: Optional[int] = None,
    t: Optional[int] = None,
    n_pca: Optional[int] = None,
    solver: str = "approximate",
    decay: Optional[float] = None,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    scale_genes: bool = True,
    min_gene_std: float = 1e-2,
    center_genes: bool = True,
    shrink_thresh: float = 0.1,
    column_rescale: bool = True,
    colscale_clip: float = 5.0,
    **kwargs,
):
    """
    Denoise a raw UMI count matrix using a diffusion‑based approach
    (MAGIC with a few principled tweaks).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts (dense or CSR/CSC sparse).

    knn, t, n_pca, decay, knn_max : int / float, optional
        Graph / diffusion hyper‑parameters.  If ``None`` they are chosen
        automatically from the data size (see code).

    solver : {{'exact', 'approximate'}}, default ``'approximate'``
        Whether to use the Nyström approximation (fast, memory‑efficient).

    scale_genes : bool, default True
        Perform robust per‑gene median / MAD scaling before graph construction.

    shrink_thresh : float, default 0.1
        Values below this are set to zero after the final rescaling – helps
        the Poisson loss.

    column_rescale : bool, default True
        After the inverse variance‑stabilising transform each gene is multiplied
        by a factor that matches its original total UMI count (clipped).

    colscale_clip : float, default 5.0
        Max absolute fold‑change applied during column re‑scaling.

    random_state, n_jobs, verbose : passed to ``graphtools.Graph``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (non‑negative) counts.
    """
    # ------------------------------------------------------------------ #
    # 0️⃣  Light sanity check & optional early‑exit for huge matrices
    # ------------------------------------------------------------------ #
    X = scp_utils.toarray(X)  # ensure we have a NumPy / SciPy array
    if X.ndim != 2:
        raise ValueError("Input X must be a 2‑D array (cells × genes)")

    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input shape:", X.shape)

    # ------------------------------------------------------------------ #
    # 1️⃣  Choose sensible defaults when the user did not specify them
    # ------------------------------------------------------------------ #
    if knn is None:
        knn = max(10, min(30, int(np.sqrt(n_cells))))
    if t is None:
        t = 3 if n_cells > 2000 else 2
    if n_pca is None:
        n_pca = min(50, n_cells // 5, n_genes)
    if decay is None:
        decay = 0.9 if n_cells > 5000 else 1.0
    if knn_max is None:
        knn_max = knn * 5

    # ------------------------------------------------------------------ #
    # 2️⃣  √‑transform + library normalisation (sum == 1 after this step)
    # ------------------------------------------------------------------ #
    X_sqrt = _sqrt_transform(X)                       # √(counts)
    X_norm, libsize = _library_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # each row now sums to 1 (in √‑space)

    # ------------------------------------------------------------------ #
    # 3️⃣  Robust per‑gene centering / scaling (optional)
    # ------------------------------------------------------------------ #
    if scale_genes:
        X_work, gene_center, gene_std = _robust_center_and_scale(
            X_norm,
            min_std=min_gene_std,
            center=center_genes,
            scale=True,
        )
    else:
        gene_center = np.zeros(n_genes, dtype=X.dtype)
        gene_std = np.ones(n_genes, dtype=X.dtype)
        X_work = X_norm.copy()

    # ------------------------------------------------------------------ #
    # 4️⃣  Build the affinity graph
    # ------------------------------------------------------------------ #
    graph = _build_graph(
        X_work,
        knn=knn,
        decay=decay,
        knn_max=knn_max,
        n_pca=n_pca,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    diff_op = graph.diff_op

    # ------------------------------------------------------------------ #
    # 5️⃣  Choose the representation used for diffusion
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data_for_diffusion = graph.data_nu
    else:
        data_for_diffusion = scp_utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------ #
    # 6️⃣  Diffuse the data
    # ------------------------------------------------------------------ #
    X_imp = _diffuse(
        data=data_for_diffusion,
        diff_op=diff_op,
        t=t,
        solver=solver,
        graph=graph,
        verbose=verbose,
    )

    # ------------------------------------------------------------------ #
    # 7️⃣  Undo the robust gene‑wise scaling
    # ------------------------------------------------------------------ #
    X_imp = X_imp * gene_std + gene_center

    # ------------------------------------------------------------------ #
    # 8️⃣  Inverse variance‑stabilising transform (multiply * libsize then square)
    # ------------------------------------------------------------------ #
    #   X_imp is still in the √‑normalised space (rows sum ≈ 1).  Multiplying by
    #   the original √‑library size restores the approximate √‑counts, after
    #   which we square to obtain raw‑count space.
    libsize_col = libsize[:, np.newaxis]                     # (cells, 1)
    X_imp = X_imp * libsize_col                               # back to √‑counts
    denoised = np.square(X_imp)                               # raw‑count scale

    # ------------------------------------------------------------------ #
    # 9️⃣  Optional per‑gene re‑scaling to preserve original gene totals
    # ------------------------------------------------------------------ #
    if column_rescale:
        gene_sum_original = X.sum(axis=0)                     # original raw totals
        gene_sum_denoised = denoised.sum(axis=0)              # after back‑transform
        # Avoid division by zero – keep the factor =1 if the denoised gene has 0 total.
        scale_factor = np.where(
            gene_sum_denoised > 0,
            gene_sum_original / gene_sum_denoised,
            1.0,
        )
        # Clip extreme factors to prevent runaway inflation.
        scale_factor = np.clip(
            scale_factor, 1.0 / colscale_clip, colscale_clip
        )
        denoised = denoised * scale_factor  # broadcasting over rows

    # ------------------------------------------------------------------ #
    # 1️⃣0️⃣  Small‑value shrinkage (zero‑out near‑zeros – improves Poisson NLL)
    # ------------------------------------------------------------------ #
    if shrink_thresh > 0:
        denoised[denoised < shrink_thresh] = 0.0

    # ------------------------------------------------------------------ #
    # 1️⃣1️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------ #
    denoised[denoised < 0] = 0.0

    if verbose:
        print("[magic_denoise] Finished – total sum of denoised matrix:",
              denoised.sum())

    return denoised
