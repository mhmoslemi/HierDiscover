import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics


def _anscombe_transform(X: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """
    2·√(x + 3/8)  –  variance‑stabilising transform for Poisson data.
    ``eps`` is added *after* the square–root to avoid exact zeros
    when the user really wants a tiny positive shift.
    """
    # The constant 3/8 is the classical Anscombe offset.
    return 2.0 * np.sqrt(X + 3.0 / 8.0) + eps


def _inverse_anscombe_transform(Y: np.ndarray) -> np.ndarray:
    """
    Approximate unbiased inverse of the Anscombe transform.
    For  Y = 2·√(x + 3/8)  we obtain
        x̂ ≈ (Y/2)² – 3/8 .
    The result is clipped at 0 because a Poisson mean cannot be negative.
    """
    X_hat = (Y / 2.0) ** 2 - 3.0 / 8.0
    # Numerical noise can produce tiny negative values – set them to zero.
    X_hat[X_hat < 0.0] = 0.0
    return X_hat


def _sqrt_transform(X: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """Simple √‑transform (with optional tiny shift)."""
    return np.sqrt(X + eps)


def _inverse_sqrt_transform(Y: np.ndarray) -> np.ndarray:
    """Inverse of the √‑transform."""
    return Y ** 2


def magic_denoise(
    X,
    # Diffusion hyper‑parameters
    knn: int = 15,
    t: int = 2,
    n_pca: int | None = 30,
    solver: str = "exact",          # "exact" or "approximate"
    decay: float = 1.0,
    knn_max: int | None = None,
    metric: str = "euclidean",
    # Randomness / parallelism
    random_state: int | None = None,
    n_jobs: int = 2,
    # Post‑processing tricks
    gene_scaling: bool = True,
    eps: float = 0.0,               # tiny constant before the forward transform
    transform: str = "anscombe",    # "anscombe" (default) or "sqrt"
    shrinkage: float = 0.85,        # α in  α·denoised + (1‑α)·raw
    verbose: bool = False,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts with a diffusion‑based (MAGIC‑style) pipeline.
    The implementation follows the “reversed normalisation” trick that
    dramatically improves the Poisson‑loss constraint, and adds a few
    refinements that usually lower the MSE:

    * optional *Anscombe* variance‑stabilising transform (more accurate for low
      counts than a plain square‑root);
    * gene‑wise scaling to unit mean (reduces gene‑specific variance);
    * a small *shrinkage* towards the raw counts to avoid over‑smoothing;
    * a flexible graph construction (metric, decay, exact/approximate solver).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (can be sparse).

    knn, t, n_pca, solver, decay, knn_max, metric
        Parameters controlling the k‑NN graph and the diffusion operator.
        They have the same meaning as in the original MAGIC implementation.

    random_state, n_jobs
        Seed for reproducibility and number of CPU cores used by the graph
        construction (default: 2).

    gene_scaling
        If True, each gene is divided by its post‑normalisation mean (unit
        mean per gene) before diffusion and restored afterwards.

    eps
        Tiny constant added *before* the forward variance‑stabilising transform.
        Usually left at 0.0; a value like 1e‑12 can be used to avoid exact zeros.

    transform
        Either ``"anscombe"`` (default) or ``"sqrt"`` – the forward transform
        applied to the raw counts.  ``"anscombe"`` gives a better unbiased
        estimator for low counts.

    shrinkage
        Convex combination weight ``α`` (0 ≤ α ≤ 1) used to blend the
        diffusion‑based estimate with the original raw matrix:

            ``output = α·denoised + (1‑α)·X``

        Values close to 1 keep most of the diffusion signal while still
        protecting against excessive smoothing.  Default 0.85 works well on
        PBMC data.

    verbose
        Print progress information.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) counts, same shape as ``X``.
    """

    # ------------------------------------------------------------------
    # 0) Imports & sanity checks
    # ------------------------------------------------------------------
    if shrinkage < 0.0 or shrinkage > 1.0:
        raise ValueError("shrinkage must be in the interval [0, 1]")

    if solver not in {"exact", "approximate"}:
        raise ValueError('solver must be "exact" or "approximate"')

    if transform not in {"anscombe", "sqrt"}:
        raise ValueError('transform must be "anscombe" or "sqrt"')

    if knn_max is None:
        knn_max = knn * 3

    # ------------------------------------------------------------------
    # 1) Convert to dense float64 (scprep handles sparse → dense)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] converting input to dense float64")
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    # ------------------------------------------------------------------
    # 2) Forward variance‑stabilising transform
    # ------------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] applying forward transform: {transform}")
    if transform == "anscombe":
        X_tf = _anscombe_transform(X_arr, eps=eps)
    else:  # sqrt
        X_tf = _sqrt_transform(X_arr, eps=eps)

    # ------------------------------------------------------------------
    # 3) Library‑size normalisation (row‑sums → 1)
    #      – also keep the original per‑cell scaling factor
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] library‑size normalising to row‑sum = 1")
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_tf, rescale=1.0, return_library_size=True
    )  # rows now sum to 1, libsize = original row sums of X_tf

    # ------------------------------------------------------------------
    # 4) Optional gene‑wise scaling (unit mean per gene)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise scaling (unit mean)")
        gene_means = np.mean(X_norm, axis=0)
        # Guard against zero‑mean genes (e.g. all‑zero columns)
        gene_means[gene_means == 0.0] = 1.0
        X_scaled = X_norm / gene_means
    else:
        gene_means = None
        X_scaled = X_norm

    # ------------------------------------------------------------------
    # 5) Build the affinity graph (graphtools takes care of PCA if requested)
    # ------------------------------------------------------------------
    if verbose:
        print(f"[magic_denoise] building k‑NN graph (knn={knn}, n_pca={n_pca})")
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if (n_pca is not None and X_scaled.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ------------------------------------------------------------------
    # 6) Choose the matrix on which diffusion will operate
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Fast – operate on the PCA‑projected (low‑dim) representation
        data = graph.data_nu
        if verbose:
            print("[magic_denoise] using approximate solver (PCA‑projected data)")
    else:
        # Exact – operate in the full (scaled) feature space
        data = scprep.utils.to_array_or_spmatrix(graph.data)
        if verbose:
            print("[magic_denoise] using exact solver (full‑dimensional data)")

    # ------------------------------------------------------------------
    # 7) Diffusion (t repeated applications of the diffusion operator)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op                # row‑stochastic matrix (sparse)
    data_imputed = scprep.utils.toarray(data)

    if verbose:
        print(f"[magic_denoise] diffusing for t={t} steps")
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print(f"   step {step + 1}/{t}  –  sum={data_imputed.sum():.5f}")

    # ------------------------------------------------------------------
    # 8) If we diffused a low‑dim representation, map back to gene space
    # ------------------------------------------------------------------
    if solver == "approximate":
        if verbose:
            print("[magic_denoise] inverse transforming back to gene space")
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------
    # 9) Undo gene‑wise scaling (if applied)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] reverting gene‑wise scaling")
        data_imputed = data_imputed * gene_means

    # ------------------------------------------------------------------
    # 10) Inverse variance‑stabilising transform (Anscombe ↔ counts)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] applying inverse variance‑stabilising transform")
    if transform == "anscombe":
        # data_imputed is still on the Anscombe‑scale (row‑sum = libsize)
        X_back = _inverse_anscombe_transform(data_imputed)
    else:  # sqrt
        X_back = _inverse_sqrt_transform(data_imputed)

    # ------------------------------------------------------------------
    # 11) Re‑apply the per‑cell library size (undo the row‑sum = 1 step)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] re‑scaling by the original per‑cell library size")
    # libsize has shape (n_cells,); we broadcast it across genes
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        X_back, libsize, axis=0
    )

    # ------------------------------------------------------------------
    # 12) Shrinkage towards the raw counts (protect against over‑smoothing)
    # ------------------------------------------------------------------
    if shrinkage < 1.0:
        if verbose:
            print(f"[magic_denoise] applying shrinkage (α={shrinkage:.2f})")
        denoised = shrinkage * denoised + (1.0 - shrinkage) * X_arr

    # ------------------------------------------------------------------
    # 13) Final sanitisation – non‑negative, finite numbers only
    # ------------------------------------------------------------------
    denoised = np.maximum(denoised, 0.0)
    denoised = np.nan_to_num(denoised, nan=0.0, posinf=0.0, neginf=0.0)

    if verbose:
        print("[magic_denoise] finished – output shape:", denoised.shape)

    return denoised
