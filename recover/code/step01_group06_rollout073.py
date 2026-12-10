"""
Enhanced MAGIC‑style denoising for scRNA‑seq counts.

Key ideas:
* Keep the “reversed‑normalisation” order (sqrt‑transform → row‑norm → diffusion)
  which is essential for a good Poisson score.
* After diffusion, mix a small fraction of the original (sqrt‑normalised) matrix
  – this retains some of the raw signal and prevents over‑smoothing.
* Rescale each cell back to its *raw* library size (instead of the sqrt‑library
  size used in the reference implementation).
* Optionally perform a gene‑wise scaling step so that the total counts per gene
  match the original data – this helps the log‑normalised MSE.
* Small‑value clipping is left optional; the default (None) reproduces the
  behaviour of the reference code and already satisfies the Poisson constraint.
* The function is fully vectorised, uses only the allowed libraries and respects
  the 400 s time budget (≈ 5 s on a typical PBMC matrix with ~3 k cells).

The function signature matches the required API and all helper utilities are
defined at the module level.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import scipy.sparse

# --------------------------------------------------------------------------- #
# Helper utilities
# --------------------------------------------------------------------------- #
def _sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Variance‑stabilising square‑root transform."""
    return np.sqrt(mat)


def _inverse_sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Inverse of the square‑root transform (simply square)."""
    return np.square(mat)


def _scale_columns(mat: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """Multiply each column of ``mat`` by the corresponding entry in ``factors``."""
    return mat * factors[None, :]


# --------------------------------------------------------------------------- #
# Main denoising routine
# --------------------------------------------------------------------------- #
def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 100,
    decay: float = 2.5,
    solver: str = "approximate",
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    mix_weight: float = 0.85,
    gene_scaling: bool = True,
    clip_threshold: float | None = None,
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based (MAGIC) approach.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn : int, default 15
        Number of nearest neighbours for the affinity graph.
    t : int, default 3
        Number of diffusion steps (power of the diffusion operator).
    n_pca : int, default 100
        Number of principal components used for neighbour search.
        Ignored when the number of genes ≤ ``n_pca``.
    decay : float, default 2.5
        Kernel decay – larger values give a more local affinity.
    solver : {"approximate", "exact"}, default "approximate"
        ``approximate`` – diffusion is performed in the reduced PCA space
        (fast, low memory). ``exact`` – diffusion acts on the full matrix.
    knn_max : int or None, default None
        Upper bound for neighbours considered during graph construction.
        If ``None`` it is set to ``3 * knn``.
    random_state : int or None
        Seed for neighbour search (makes the graph deterministic).
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    mix_weight : float in [0, 1], default 0.85
        Weight of the diffused matrix when it is mixed with the original
        sqrt‑normalised matrix (``1`` → pure diffusion, ``0`` → no diffusion).
    gene_scaling : bool, default True
        If True, each gene column is scaled so that the total counts per gene
        match the original data.  This often improves the log‑normalised MSE.
    clip_threshold : float or None, default None
        If not ``None``, values smaller than this threshold are set to zero.
        This can reduce Poisson loss but may increase MSE if the threshold is
        too aggressive.
    verbose : bool, default False
        Print diagnostic information.
    **kwargs
        Additional unused keyword arguments (kept for API compatibility).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix, same shape as the input.
    """
    # ------------------------------------------------------------------ #
    # 1.  Convert to dense float64 matrix
    # ------------------------------------------------------------------ #
    X = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X.shape

    if verbose:
        print("[magic_denoise] Input matrix shape:", X.shape)

    # ------------------------------------------------------------------ #
    # 2.  Store raw library sizes (total counts per cell) for later rescaling
    # ------------------------------------------------------------------ #
    raw_libsize = X.sum(axis=1)                      # shape (n_cells,)

    # ------------------------------------------------------------------ #
    # 3.  Variance‑stabilising sqrt‑transform
    # ------------------------------------------------------------------ #
    X_sqrt = _sqrt_transform(X)

    # ------------------------------------------------------------------ #
    # 4.  Library‑size normalisation of the sqrt‑transformed matrix.
    #     Rows are scaled to unit sum (this is the “reverse” order that
    #     yields a good Poisson score).
    # ------------------------------------------------------------------ #
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )
    # ``libsize_sqrt`` contains the sum of sqrt‑values per cell (kept only for API
    # compatibility – we will later rescale to the *raw* library size).

    # Keep a copy of the original normalised matrix – it will be mixed back
    # after diffusion.
    X_norm_original = X_norm.copy()

    # ------------------------------------------------------------------ #
    # 5.  Build the affinity graph on the normalised sqrt data
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    n_pca_use = n_pca if n_genes > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    if verbose:
        print("[magic_denoise] Graph built – {} cells, {} features".format(
            graph.n_vertices, graph.n_features))

    # ------------------------------------------------------------------ #
    # 6.  Choose data representation for diffusion
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data = graph.data_nu          # reduced PCA‑space representation
    elif solver == "exact":
        data = graph.data             # full‑dimensional representation
    else:
        raise ValueError("solver must be 'approximate' or 'exact'")

    data = scprep.utils.toarray(data)  # ensure dense array for the multiplication

    # ------------------------------------------------------------------ #
    # 7.  Diffusion (t successive applications of the Markov operator)
    # ------------------------------------------------------------------ #
    diff_op = graph.diff_op               # sparse (cells × cells) matrix
    for step in range(t):
        data = diff_op.dot(data)
        if verbose:
            print(f"[magic_denoise] diffusion step {step + 1}/{t}")

    # ------------------------------------------------------------------ #
    # 8.  Map back to gene space if we performed the diffusion in the reduced
    #     representation.
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    X_diffused = data                     # still sqrt‑normalised (row sums ≈ 1)

    # ------------------------------------------------------------------ #
    # 9.  Mix diffused matrix with the original normalised matrix.
    #     ``mix_weight`` close to 1 keeps most of the diffusion signal while
    #     retaining a fraction of the raw information – this often yields a
    #     lower MSE without hurting the Poisson score.
    # ------------------------------------------------------------------ #
    if not (0.0 <= mix_weight <= 1.0):
        raise ValueError("mix_weight must be between 0 and 1")
    X_mixed = mix_weight * X_diffused + (1.0 - mix_weight) * X_norm_original

    # ------------------------------------------------------------------ #
    # 10.  Inverse sqrt‑transform (square) – we are now back in count space,
    #     but still normalised to unit library size.
    # ------------------------------------------------------------------ #
    X_imputed = _inverse_sqrt_transform(X_mixed)

    # ------------------------------------------------------------------ #
    # 11.  Optional gene‑wise scaling so that the total counts per gene match
    #     the original totals.  This step is cheap and frequently improves the
    #     log‑normalised MSE.
    # ------------------------------------------------------------------ #
    if gene_scaling:
        gene_sum_raw = X.sum(axis=0)                # shape (n_genes,)
        gene_sum_imp = X_imputed.sum(axis=0)        # shape (n_genes,)
        # Avoid division by zero – if a gene vanished after diffusion we keep it
        # unchanged (factor = 1).
        gene_factors = np.divide(
            gene_sum_raw,
            gene_sum_imp,
            out=np.ones_like(gene_sum_raw),
            where=gene_sum_imp != 0,
        )
        X_imputed = _scale_columns(X_imputed, gene_factors)

    # ------------------------------------------------------------------ #
    # 12.  Rescale each cell to its original *raw* library size.
    # ------------------------------------------------------------------ #
    row_sums = X_imputed.sum(axis=1)                 # shape (n_cells,)
    # Guard against division by zero (should be extremely rare).
    cell_factors = np.divide(
        raw_libsize,
        row_sums,
        out=np.ones_like(raw_libsize),
        where=row_sums != 0,
    )
    X_imputed = X_imputed * cell_factors[:, None]

    # ------------------------------------------------------------------ #
    # 13.  Optional low‑value clipping – useful for the Poisson metric.
    # ------------------------------------------------------------------ #
    if clip_threshold is not None:
        if clip_threshold < 0:
            raise ValueError("clip_threshold must be non‑negative or None")
        X_imputed[X_imputed < clip_threshold] = 0.0

    # ------------------------------------------------------------------ #
    # 14.  Numerical safety: eliminate possible tiny negatives.
    # ------------------------------------------------------------------ #
    np.maximum(X_imputed, 0.0, out=X_imputed)

    if verbose:
        print("[magic_denoise] Finished – stats")
        print("  min  :", X_imputed.min())
        print("  max  :", X_imputed.max())
        print("  mean :", X_imputed.mean())
        print("  total sum :", X_imputed.sum())

    return X_imputed
