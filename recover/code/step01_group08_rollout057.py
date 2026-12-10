"""
Improved MAGIC‑style denoising for scRNA‑seq count matrices.

The function follows the “reversed normalisation” protocol:
    1) variance‑stabilise the raw counts (sqrt or Anscombe);
    2) library‑size normalise the transformed matrix (rows sum to 1);
    3) build a neighbour graph on a set of highly‑variable genes;
    4) diffuse the *full* normalised matrix;
    5) combine the diffused matrix with the original one using a gene‑specific
       weight that depends on detection rate (highly expressed genes stay
       close to the original);
    6) apply the inverse variance‑stabilising transform and clip negatives.

The implementation uses only the allowed libraries and stays well below the
400 s runtime budget for typical PBMC data (a few thousand cells, a few
thousand genes).  Hyper‑parameters are exposed via ``**kwargs`` and have
sensible defaults that work well for the benchmark dataset.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import graphtools
import scprep
import warnings


# ----------------------------------------------------------------------
# Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _anscombe_transform(counts: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform: 2*sqrt(x + 3/8)."""
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def _inverse_anscombe(transformed: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform (may produce small negatives)."""
    # (y/2)^2 - 3/8
    inv = (transformed / 2.0) ** 2 - 3.0 / 8.0
    return np.maximum(inv, 0.0)


def _select_hvgs_by_detection(
    X_norm: np.ndarray, n_hvgs: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Select highly‑variable genes using the detection‑rate (fraction of cells
    with a non‑zero entry).  Returns the indices of the selected genes and a
    boolean mask for the full gene set.
    """
    # detection rate per gene (fraction of cells where expression > 0)
    detection = np.mean(X_norm > 0, axis=0)

    if n_hvgs >= X_norm.shape[1]:
        selected = np.arange(X_norm.shape[1])
        mask = np.ones(X_norm.shape[1], dtype=bool)
        return selected, mask

    # pick the genes with the largest detection rates
    selected = np.argpartition(detection, -n_hvgs)[-n_hvgs:]
    selected = np.sort(selected)  # monotonic order (optional)
    mask = np.zeros(X_norm.shape[1], dtype=bool)
    mask[selected] = True
    return selected, mask


def _build_diffusion_operator(
    X_hvg: np.ndarray,
    knn: int,
    n_pca: int,
    decay: float,
    knn_max: Optional[int],
    random_state: Optional[int],
    n_jobs: int,
) -> graphtools.Graph:
    """
    Construct a row‑stochastic diffusion operator on the HVG space.
    The returned object contains the sparse matrix ``diff_op``.
    """
    # ``knn_max`` is the maximum number of neighbours examined during the
    # approximate NN search; the default is 3 × knn.
    if knn_max is None:
        knn_max = knn * 3

    # ``graphtools.Graph`` automatically applies PCA (if n_pca is not None)
    # and builds a symmetric, density‑adjusted affinity matrix.
    graph = graphtools.Graph(
        X_hvg,
        n_pca=n_pca if X_hvg.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _gene_weight_from_detection(
    X_norm: np.ndarray,
) -> np.ndarray:
    """
    Compute a gene‑wise weight in [0, 1] that favours genes with high detection
    rates (i.e. less dropout).  The weight is ``det / (det + median(det))``.
    """
    detection = np.mean(X_norm > 0, axis=0)  # shape (n_genes,)
    median_det = np.median(detection)
    # Avoid division by zero – if median_det == 0 the data are all zeros.
    if median_det == 0:
        return np.ones_like(detection)  # fall back to full weight
    weight = detection / (detection + median_det)
    # Clip for numerical safety.
    weight = np.clip(weight, 0.0, 1.0)
    return weight  # shape (n_genes,)


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(X, **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC diffusion.
    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).  The function returns a
        dense ``np.ndarray`` of type ``float64`` with the same shape.
    **kwargs
        Optional hyper‑parameters (defaults are tuned for PBMC):
            knn          : int, default 15
                Number of nearest neighbours for the graph.
            t            : int, default 3
                Diffusion time (repeated multiplication of the diffusion
                operator).
            n_pca        : int, default 50
                Number of principal components used for graph construction.
            decay        : float, default 1.0
                Exponential decay factor for the kernel (1.0 = no additional
                decay).
            knn_max      : int or None, default None (=> knn*3)
                Upper bound on the number of neighbours explored during the
                approximate NN search.
            random_state : int or np.random.RandomState, default None
                Seed for reproducible neighbour search.
            n_jobs       : int, default 2
                Number of parallel threads used by ``graphtools``.
            n_hvgs       : int, default 2000
                Number of highly‑variable genes used to build the graph.
                If ``None`` all genes are used.
            transform    : str, default "anscombe"
                Variance‑stabilising transform: "sqrt" or "anscombe".
            verbose      : bool, default False
                Print progress information.
    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still in the original count scale, i.e. no
        additional normalisation).  The array is ready for the supplied
        ``evaluate_mse`` / ``evaluate_poisson`` utilities.
    """
    # ------------------------------------------------------------------
    # 1.  Import locally (keeps import time low when the module is loaded)
    # ------------------------------------------------------------------
    import numpy as np
    import scprep
    import warnings

    # ------------------------------------------------------------------
    # 2.  Parse hyper‑parameters
    # ------------------------------------------------------------------
    knn = kwargs.get("knn", 15)
    t = kwargs.get("t", 3)
    n_pca = kwargs.get("n_pca", 50)
    decay = kwargs.get("decay", 1.0)
    knn_max = kwargs.get("knn_max", None)
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 2)  # we have 2 CPUs in the sandbox
    n_hvgs = kwargs.get("n_hvgs", 2000)
    transform = kwargs.get("transform", "anscombe")  # "sqrt" or "anscombe"
    verbose = kwargs.get("verbose", False)

    # ------------------------------------------------------------------
    # 3.  Input handling – convert to dense float64
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input matrix: {:d} cells × {:d} genes".format(n_cells, n_genes))

    # ------------------------------------------------------------------
    # 4.  Variance‑stabilising transform (sqrt or Anscombe)
    # ------------------------------------------------------------------
    if transform == "anscombe":
        X_trans = _anscombe_transform(X)
        if verbose:
            print("[magic_denoise] Using Anscombe transform.")
    elif transform == "sqrt":
        X_trans = np.sqrt(X)
        if verbose:
            print("[magic_denoise] Using simple sqrt transform.")
    else:
        raise ValueError("transform must be 'sqrt' or 'anscombe'")

    # ------------------------------------------------------------------
    # 5.  Library‑size normalisation in the transformed space.
    #     Rows are scaled to sum = 1 (the returned library size is kept for
    #     optional downstream scaling – we do not need it for the MSE metric).
    # ------------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    if verbose:
        print("[magic_denoise] Library‑size normalisation completed. "
              "Mean library size (transformed) = {:.2f}".format(libsize.mean()))

    # ------------------------------------------------------------------
    # 6.  Highly‑variable‑gene selection (based on detection rate)
    # ------------------------------------------------------------------
    max_hvgs = n_genes if n_hvgs is None else min(n_hvgs, n_genes)
    if max_hvgs < n_genes:
        hvgs_idx, hvgs_mask = _select_hvgs_by_detection(X_norm, max_hvgs)
        X_hvg = X_norm[:, hvgs_idx]
        if verbose:
            print("[magic_denoise] Selected {:d} HVGs (out of {:d})".format(max_hvgs, n_genes))
    else:
        hvgs_idx = np.arange(n_genes)
        hvgs_mask = np.ones(n_genes, dtype=bool)
        X_hvg = X_norm
        if verbose:
            print("[magic_denoise] Using all genes for the graph.")

    # ------------------------------------------------------------------
    # 7.  Build diffusion operator on the HVG space
    # ------------------------------------------------------------------
    graph = _build_diffusion_operator(
        X_hvg,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    diff_op = graph.diff_op  # sparse, row‑stochastic (cells × cells)

    if verbose:
        nnz = getattr(diff_op, "nnz", None)
        if nnz is None:
            nnz = np.count_nonzero(diff_op)
        print("[magic_denoise] Diffusion operator built – shape {}, nnz = {}"
              .format(diff_op.shape, nnz))

    # ------------------------------------------------------------------
    # 8.  Diffuse the *full* normalised matrix.
    # ------------------------------------------------------------------
    # We keep the original normalised matrix `X_norm` to use later for
    # adaptive gene‑wise weighting.
    imputed = X_norm
    for step in range(t):
        imputed = diff_op.dot(imputed)
        if verbose:
            print("[magic_denoise] Diffusion step {}/{}".format(step + 1, t))

    # ------------------------------------------------------------------
    # 9.  Adaptive gene‑wise weighting between original and diffused signal.
    # ------------------------------------------------------------------
    # Genes that are frequently detected keep more of their original value,
    # while dropout‑prone genes rely more on the diffusion estimate.
    gene_weight = _gene_weight_from_detection(X_norm)  # (n_genes,)
    # Broadcast to (cells, genes)
    w_orig = gene_weight[np.newaxis, :]          # shape (1, n_genes)
    w_diff = 1.0 - w_orig

    # Linear combination
    combined = X_norm * w_orig + imputed * w_diff

    # ------------------------------------------------------------------
    # 10.  Inverse variance‑stabilising transform.
    # ------------------------------------------------------------------
    if transform == "anscombe":
        denoised = _inverse_anscombe(combined)
    else:  # sqrt
        denoised = np.square(combined)

    # Clip any tiny negative values that may arise from numerical noise.
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        total = denoised.sum()
        print("[magic_denoise] Finished – total counts after inverse transform: {:.2f}".format(total))

    # ------------------------------------------------------------------
    # 11.  Return a dense ndarray of the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
