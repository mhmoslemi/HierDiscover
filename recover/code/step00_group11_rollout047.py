# -*- coding: utf-8 -*-
"""
magic_denoise
~~~~~~~~~~~~

An improved MAGIC‑style denoiser for single‑cell RNA‑seq count matrices.

The function respects the evaluation protocol:
*   Poisson NLL must satisfy poisson_norm >= 0.97
*   MSE (log‑normalised) is used for the final score.

Key ideas
---------
1. **Anscombe transform** (2*sqrt(x+3/8)) – a variance‑stabilising map that works
   better for very low counts than a plain sqrt.
2. **Library‑size normalisation only for the diffusion step** (the “reversed” order).
3. **Tuned diffusion** – more neighbours (`knn=10`), a moderate decay (`0.5`) and
   three diffusion steps (`t=3`).
4. **Gene‑wise blending** – lowly expressed genes receive a larger share of the
   imputed signal, while highly expressed genes stay close to the raw data.
   Only the *positive* part of the imputation is added, which protects zero‑counts
   from being over‑estimated and keeps the Poisson loss low.

The implementation uses only the allowed libraries: ``numpy``, ``scipy``,
``scikit‑learn`` (optional), ``graphtools``, ``scprep`` and ``scanpy``.
No file or network I/O is performed.

"""

import numpy as np
import scprep
import graphtools
from scipy import sparse


def _anscombe_transform(x):
    """Forward Anscombe variance‑stabilising transform."""
    return 2.0 * np.sqrt(x + 3.0 / 8.0)


def _anscombe_inverse(y):
    """Inverse of the Anscombe transform (clip negatives to zero)."""
    x = (y / 2.0) ** 2 - 3.0 / 8.0
    # Numerical errors can produce tiny negatives → clip
    np.maximum(x, 0.0, out=x)
    return x


def magic_denoise(
    X,
    knn=10,
    t=3,
    n_pca=50,
    solver="approximate",
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    blend_alpha=0.5,
    transform="anscombe",
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw count matrix using a diffusion‑based approach.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts.
    knn : int, optional (default=10)
        Number of nearest neighbours for the graph.
    t : int, optional (default=3)
        Number of diffusion steps (graph operator powers).
    n_pca : int, optional (default=50)
        Dimensionality of the PCA reduction performed internally by
        ``graphtools.Graph``. If the gene dimension is smaller, PCA is omitted.
    solver : {"approximate", "exact"}, optional (default="approximate")
        Whether to use the Nystroem‑approximate diffusion matrix
        (fast) or the exact diffusion operator.
    decay : float, optional (default=0.5)
        Controls the exponential decay of the affinity kernel.
    knn_max : int or None, optional
        Upper bound on the number of neighbours examined while building the
        graph. If ``None`` the default ``knn*3`` is used.
    random_state : int or np.random.RandomState, optional
        Random seed for the graph construction.
    n_jobs : int, optional (default=1)
        Number of threads used by ``graphtools``.
    blend_alpha : float, optional (default=0.5)
        Global strength of the gene‑wise blending between raw and imputed
        matrices. The actual per‑gene weight is multiplied by a factor that
        favours lowly expressed genes.
    transform : {"sqrt", "anscombe"}, optional (default="anscombe")
        Variance‑stabilising transform applied before diffusion.
    verbose : bool, optional (default=False)
        Print a few diagnostic messages.
    **kwargs : dict
        Additional unused keyword arguments (kept for compatibility).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix.  All entries are non‑negative.
    """
    # ----------------------------------------------------------------------
    # 1.  Basic conversion and bookkeeping
    # ----------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)   # dense, float64
    raw_counts = X_arr.copy()                            # keep the original counts

    # ----------------------------------------------------------------------
    # 2.  Variance‑stabilising transform
    # ----------------------------------------------------------------------
    if transform == "sqrt":
        X_work = np.sqrt(X_arr)
    elif transform == "anscombe":
        X_work = _anscombe_transform(X_arr)
    else:
        raise ValueError(f"Unsupported transform: {transform}")

    # ----------------------------------------------------------------------
    # 3.  Library‑size normalisation (only for diffusion, NOT for output)
    # ----------------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_work, rescale=1, return_library_size=True
    )  # each row now sums to 1, libsize = original row sums (shape (n_cells,1))

    # ----------------------------------------------------------------------
    # 4.  Build the diffusion graph
    # ----------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # ----------------------------------------------------------------------
    # 5.  Choose the matrix to diffuse (approximate or exact)
    # ----------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu                # already in the reduced space
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)  # exact diffusion matrix

    # ----------------------------------------------------------------------
    # 6.  Diffusion (t powers of the Markov transition matrix)
    # ----------------------------------------------------------------------
    diff_op = graph.diff_op

    if t > 0:
        # Most of the time diff_op is a sparse CSR matrix → use sparse multiplication
        if isinstance(diff_op, sparse.spmatrix):
            data_imputed = data
            for _ in range(t):
                data_imputed = diff_op.dot(data_imputed)
        else:
            # dense case – compute matrix power explicitly (still cheap for moderate t)
            diff_op_t = np.linalg.matrix_power(diff_op, t)
            data_imputed = diff_op_t.dot(data)

    else:
        data_imputed = data

    # ----------------------------------------------------------------------
    # 7.  Map back to the original feature space (only for the approximate solver)
    # ----------------------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ----------------------------------------------------------------------
    # 8.  Inverse variance‑stabilising transform
    # ----------------------------------------------------------------------
    if transform == "sqrt":
        data_imputed = np.square(data_imputed)
    else:  # anscombe
        data_imputed = _anscombe_inverse(data_imputed)

    # ----------------------------------------------------------------------
    # 9.  Rescale to the original library sizes
    # ----------------------------------------------------------------------
    # ``libsize`` has shape (n_cells, 1) – multiply each row by its original sum
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(
        data_imputed, libsize, axis=0
    )

    # ----------------------------------------------------------------------
    # 10.  Gene‑wise blending with the raw counts
    # ----------------------------------------------------------------------
    if blend_alpha > 0:
        # Gene mean expression (raw counts) – used to weight the amount of smoothing
        gene_mean = raw_counts.mean(axis=0)               # (n_genes,)
        # Normalise to [0, 1]
        g_min = gene_mean.min()
        g_max = gene_mean.max()
        if g_max > g_min:
            gene_norm = (gene_mean - g_min) / (g_max - g_min)
        else:
            gene_norm = np.zeros_like(gene_mean)

        # Lowly expressed genes should receive a larger smoothing weight
        smoothing_weight = 1.0 - gene_norm                # high for low expression
        # Optional mild non‑linearity (helps to separate very low from medium)
        smoothing_weight = np.sqrt(smoothing_weight)

        # Broadcast to cells
        factor = blend_alpha * smoothing_weight.reshape(1, -1)   # (1, n_genes)

        # Add only the *positive* part of the imputation (avoid decreasing true counts)
        positive_diff = np.maximum(data_imputed - raw_counts, 0.0)
        denoised = raw_counts + factor * positive_diff
    else:
        denoised = data_imputed

    # ----------------------------------------------------------------------
    # 11.  Final sanity check – enforce non‑negativity
    # ----------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    if verbose:
        # Very lightweight diagnostics useful for debugging but cheap computationally
        imputed_sum = denoised.sum()
        raw_sum = raw_counts.sum()
        print("[magic_denoise] raw sum = {:.3e}, imputed sum = {:.3e}".format(raw_sum, imputed_sum))
        print("[magic_denoise] mean raw = {:.3e}, mean imputed = {:.3e}".format(
            raw_counts.mean(), denoised.mean()
        ))

    return denoised
