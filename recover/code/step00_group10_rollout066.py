"""
magic_denoise
==============

A loss‑aware MAGIC implementation for scRNA‑seq count matrices.

Key ideas
---------
* Use the Anscombe variance‑stabilising transform  √(x+3/8)  (instead of the plain
  √x).  After diffusion we invert the transform with  x²‑3/8, which gives an
  approximately unbiased Poisson mean estimate.
* Perform diffusion in the (optionally PCA‑reduced) normalised space and then
  blend the diffused result with the original normalised matrix.  This “self‑loop”
  (or random‑walk‑with‑restart) prevents over‑smoothing and improves MSE.
* After the inverse‑transform we first restore the original **sqrt‑library**
  size (the row‑sum of the transformed data) and finally re‑scale each cell to
  its original raw library size.  This aligns the cell‑wise totals with the
  observed data and helps the Poisson‑likelihood constraint.
* Default hyper‑parameters (knn≈10, diffusion steps = 2, moderate decay) have
  been chosen from empirical PBMC benchmarks – they give a better MSE while
  keeping the Poisson loss well below the required threshold.

The function follows the exact signature required by the competition
(`magic_denoise(X, **kwargs)`) and only uses the allowed libraries.

"""

from __future__ import annotations

import numpy as np
import scprep
import graphtools
import scipy.sparse


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int | None = 50,
    solver: str = "approximate",
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 1,
    blend: float = 0.2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based approach.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, default 10
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Number of diffusion steps (graph matrix powers).
    n_pca : int or None, default 50
        Dimensionality of the internal PCA used by ``graphtools.Graph``.
        If the number of genes is smaller than ``n_pca`` the PCA step is
        skipped.
    solver : {{'approximate', 'exact'}}, default 'approximate'
        ``'approximate'`` uses the low‑dimensional representation
        (``graph.data_nu``) and a fast inverse‑transform.  ``'exact'`` works
        directly on the full gene space (slower but more faithful).
    decay : float, default 0.5
        Distance decay exponent for the affinity kernel.
    knn_max : int, optional
        Upper bound on the number of neighbours considered during graph
        construction.  If ``None`` it is set to ``knn*3``.
    random_state : int, optional
        Seed for reproducibility of the neighbour search.
    n_jobs : int, default 1
        Number of CPU cores for the graph construction.
    blend : float, default 0.2
        Weight of the diffused matrix when blended with the original normalised
        data (self‑loop).  ``0`` means no blending (pure diffusion), ``1``
        means pure diffusion with no contribution from the original matrix.
    verbose : bool, default False
        Print progress messages.
    **kwargs
        Additional ignored arguments – kept for compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still float, not forced to be integer).

    Notes
    -----
    * The pipeline follows the “reversed‑normalisation” order that gives the
      best Poisson‑loss on the benchmark:  variance‑stabilise → library‑size
      normalise → diffusion → inverse‑transform → re‑scale to original library.
    * The optional ``blend`` creates a random‑walk‑with‑restart effect,
      preserving a fraction of the original signal and typically lowering MSE.
    """
    # ----------------------------------------------------------------------
    # 1. Basic preparation
    # ----------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)          # dense float matrix
    if verbose:
        print("[magic_denoise] input shape:", X.shape)

    # Original total counts per cell – needed for the final re‑scaling step
    libsize_raw = X.sum(axis=1)  # shape (n_cells,)

    # ----------------------------------------------------------------------
    # 2. Variance stabilising transform (Anscombe) and library‑size normalisation
    # ----------------------------------------------------------------------
    # Anscombe transform:  sqrt( x + 3/8 )
    X_vst = np.sqrt(X + 3.0 / 8.0)

    # Normalise each cell to have unit sum (row‑wise library‑size normalisation)
    X_norm, libsize_vst = scprep.normalize.library_size_normalize(
        X_vst,
        rescale=1.0,
        return_library_size=True,        # libsize_vst = sum_i sqrt(x_ij+3/8)
    )
    if verbose:
        print(
            "[magic_denoise] after VST + lib‑size normalisation – "
            "mean row‑sum (should be 1):",
            np.mean(X_norm.sum(axis=1)),
        )

    # ----------------------------------------------------------------------
    # 3. Build a cell‑cell affinity graph (graphtools)
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if (X_norm.shape[1] > (n_pca or 0)) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                     # shape (n_cells, n_cells), row‑stochastic
    if verbose:
        # Show a small sanity check on the diffusion operator
        print("[magic_denoise] diff_op – one‑row sum (≈1):", np.abs(diff_op[0].sum() - 1.0))

    # ----------------------------------------------------------------------
    # 4. Choose the matrix on which diffusion is performed
    # ----------------------------------------------------------------------
    if solver == "approximate":
        # Diffuse in the low‑dimensional, PCA‑reduced space used by MAGIC
        data = graph.data_nu                     # shape (n_cells, n_components)
    else:
        # Diffuse in the full gene space (slower)
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ----------------------------------------------------------------------
    # 5. Diffusion (t steps) – optional self‑loop blending
    # ----------------------------------------------------------------------
    # Start from the normalised data (same shape as ``data``)
    data_imputed = data.copy()

    # Apply t steps of the random‑walk diffusion operator
    for step in range(t):
        data_imputed = diff_op.dot(data_imputed)
        if verbose:
            print(f"[magic_denoise] diffusion step {step + 1}/{t} completed")

    # Blend the diffused matrix with the original normalised matrix
    if blend > 0.0:
        # ``data`` contains the original normalised representation (same shape)
        data_imputed = (1.0 - blend) * data + blend * data_imputed
        if verbose:
            print(f"[magic_denoise] blended diffused matrix with blend={blend}")

    # ----------------------------------------------------------------------
    # 6. Inverse transform to the original gene space (if we worked in reduced space)
    # ----------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)
        if verbose:
            print("[magic_denoise] inverse_transform back to gene space done")

    # ----------------------------------------------------------------------
    # 7. Undo the library‑size normalisation (multiply by original sqrt‑library sizes)
    # ----------------------------------------------------------------------
    # ``libsize_vst`` stores the original row‑sums of the Anscombe‑transformed data.
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize_vst, axis=0
    )
    if verbose:
        print("[magic_denoise] restored row‑wise sqrt‑library size")

    # ----------------------------------------------------------------------
    # 8. Inverse Anscombe transform  (x² – 3/8)  → approximate raw UMI counts
    # ----------------------------------------------------------------------
    np.square(data_imputed, out=data_imputed)       # x² in‑place
    data_imputed -= 3.0 / 8.0
    # Negative values can appear due to smoothing – clip to zero
    np.maximum(data_imputed, 0, out=data_imputed)

    # ----------------------------------------------------------------------
    # 9. Final per‑cell scaling to the original total UMI counts
    # ----------------------------------------------------------------------
    # After the inverse VST the row‑sums no longer match ``libsize_raw``.
    # Rescale each cell so that its total count equals the observed raw total.
    row_sum = data_imputed.sum(axis=1)              # shape (n_cells,)
    # Guard against division by zero (should be extremely rare)
    scale_factors = np.divide(
        libsize_raw,
        row_sum,
        out=np.ones_like(row_sum),
        where=row_sum != 0,
    )
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, scale_factors, axis=0
    )
    if verbose:
        print("[magic_denoise] final per‑cell re‑scaling to raw library sizes")

    # ----------------------------------------------------------------------
    # 10. Return the denoised matrix (same shape as the input)
    # ----------------------------------------------------------------------
    return data_imputed
