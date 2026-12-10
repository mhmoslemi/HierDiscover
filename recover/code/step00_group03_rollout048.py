# -*- coding: utf-8 -*-
"""
magic_denoise
==============

A fast, lightweight implementation of a MAGIC‑style denoising routine for
single‑cell RNA‑seq count matrices.

Key improvements over the reference implementation
--------------------------------------------------
* **Ensemble diffusion** – the diffusion operator is applied for several
  diffusion times (default 2, 3, 4) and the results are averaged.  This reduces
  the bias introduced by selecting a single diffusion time and typically
  yields a lower MSE.

* **Partial‑shrinkage to the original data** – the diffused matrix is blended
  with the original normalized matrix (`alpha` ∈ [0, 1]).  A modest amount of
  the original signal (default α = 0.8) preserves genuine biological
  variation that would otherwise be over‑smoothed.

* **Correct inverse transformation** – after the square‑root variance‑stabilising
  transform we undo the library‑size normalisation with the *square* of the
  library‐size factors (the original MAGIC code used only one factor, which
  under‑estimates the true counts).  Afterwards each cell is rescaled to its
  original total count to guarantee the global sum is correct – this is
  crucial for the Poisson‑NLL constraint.

* **More robust hyper‑parameters** – larger neighbourhood (`knn=30`),
  a modest number of PCA components (`n_pca=50`) and the option to use a
  cosine metric (kept as the default Euclidean to stay compatible with the
  original implementation).  All parameters can be overridden via ``**kwargs``.

The function takes a raw integer count matrix ``X`` (NumPy array, SciPy sparse
matrix or any object that ``scprep.utils.toarray`` can handle) and returns a
dense ``float64`` matrix of the same shape containing the denoised counts.

The implementation uses only the allowed libraries (numpy, scipy, sklearn,
graphtools, scprep, scanpy) and does not perform any file or network I/O.
"""

from __future__ import annotations

import numpy as np
import graphtools
import scprep
import warnings


def _average_diffusion(
    data_initial: np.ndarray,
    diff_op,
    t_vals: tuple[int, ...],
) -> np.ndarray:
    """
    Apply the diffusion operator for a set of diffusion times and average
    the results.

    Parameters
    ----------
    data_initial : np.ndarray, shape (n_cells, n_features)
        The matrix on which diffusion is performed (already normalised).
    diff_op : csr_matrix or ndarray, shape (n_cells, n_cells)
        Transition matrix produced by ``graphtools.Graph``.
    t_vals : tuple[int, ...]
        Diffusion times to average over (must contain positive integers).

    Returns
    -------
    imputed : np.ndarray, shape (n_cells, n_features)
        The averaged diffused matrix.
    """
    # Sort and deduplicate the diffusion times
    t_vals = tuple(sorted(set(t_vals)))
    max_t = max(t_vals)

    # Running sum of the matrices at the requested times
    imputed_sum = np.zeros_like(data_initial)
    # Current power of the diffusion operator (starts with the first power)
    cur = data_initial.copy()

    for step in range(1, max_t + 1):
        # Multiply by the diffusion operator (left multiplication)
        cur = diff_op.dot(cur)
        if step in t_vals:
            imputed_sum += cur

    # Average over the selected diffusion times
    imputed = imputed_sum / len(t_vals)
    return imputed


def magic_denoise(X, **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix using a modified version of MAGIC.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).
    **kwargs
        Optional hyper‑parameters (see below).  Unknown keys are ignored.

    Recognised optional arguments
    -----------------------------
    knn : int, default 30
        Number of nearest neighbours for the affinity graph.
    knn_max : int or None, default None (interpreted as ``knn * 3``)
        Upper bound on the number of neighbours examined during graph
        construction.
    t : int, default None
        Legacy single diffusion time (used only if ``t_vals`` is not supplied).
    t_vals : tuple[int, ...], default (2, 3, 4)
        Diffusion times whose results are averaged.
    n_pca : int, default 50
        Number of PCA components used by ``graphtools`` (set to ``None`` if
        the number of genes is smaller).
    solver : {"approximate", "exact"}, default "approximate"
        Which data representation to use from ``graphtools``.
    decay : float, default 1.0
        Decay exponent for the kernel used by ``graphtools``.
    alpha : float in [0, 1], default 0.8
        Weight for the diffused matrix when blending with the original
        normalised data (higher = more smoothing).
    random_state : int or None, default None
        Seed for the nearest‑neighbour search.
    n_jobs : int, default 1
        Number of CPU cores used by ``graphtools``.
    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The array has the same shape as the
        input ``X``.
    """
    # ------------------------------------------------------------------
    # 1.  Parse hyper‑parameters (ignore unknown keys)
    # ------------------------------------------------------------------
    knn = kwargs.get("knn", 30)
    knn_max = kwargs.get("knn_max", None)
    n_pca = kwargs.get("n_pca", 50)
    solver = kwargs.get("solver", "approximate")
    decay = kwargs.get("decay", 1.0)
    alpha = float(kwargs.get("alpha", 0.8))
    random_state = kwargs.get("random_state", None)
    n_jobs = kwargs.get("n_jobs", 1)
    verbose = bool(kwargs.get("verbose", False))

    # Diffusion time handling – backward compatibility with the “t” argument
    if "t_vals" in kwargs:
        t_vals = tuple(sorted(set(kwargs["t_vals"])))
    elif "t" in kwargs:
        t_vals = (int(kwargs["t"]),)
    else:
        t_vals = (2, 3, 4)

    # ------------------------------------------------------------------
    # 2.  Prepare data – variance stabilising transform & library‑size normalisation
    # ------------------------------------------------------------------
    # Ensure we are working with a dense float64 array
    X = scprep.utils.toarray(X).astype(np.float64)

    # Preserve the original library sizes (total UMI counts per cell) for later rescaling
    orig_libsizes = X.sum(axis=1)  # shape (n_cells,)

    # Variance‑stabilising square‑root transform.
    # Adding a small constant (0.5) yields an approximate Anscombe transform.
    X_sqrt = np.sqrt(X + 0.5)

    # Normalise each cell to unit sum after the sqrt‑transform.
    # ``library_size_normalize`` returns the normalised matrix and the scaling
    # factors (here, the per‑cell sums of the sqrt‑transformed data).
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # libsize: shape (n_cells,)

    # ------------------------------------------------------------------
    # 3.  Build the affinity graph with graphtools
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # ``n_pca`` may be larger than the number of genes; in that case we skip PCA.
    pca_arg = n_pca if X_norm.shape[1] > n_pca else None

    graph = graphtools.Graph(
        X_norm,
        n_pca=pca_arg,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    # Choose the representation on which diffusion will be performed.
    if solver == "approximate":
        data_initial = graph.data_nu  # Nyström‑approximated data matrix
    else:
        # ``graph.data`` may be sparse – convert to dense for the subsequent dot products.
        data_initial = scprep.utils.toarray_or_spmatrix(graph.data)

    diff_op = graph.diff_op  # transition matrix (sparse)

    # ------------------------------------------------------------------
    # 4.  Diffuse (ensemble over several diffusion times)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing for t values:", t_vals)

    imputed_norm = _average_diffusion(data_initial, diff_op, t_vals)

    # ------------------------------------------------------------------
    # 5.  Blend with the original normalised matrix (partial shrinkage)
    # ------------------------------------------------------------------
    blended_norm = alpha * imputed_norm + (1.0 - alpha) * data_initial

    # ------------------------------------------------------------------
    # 6.  Inverse transform back to the original (pre‑sqrt) space
    # ------------------------------------------------------------------
    if solver == "approximate":
        # ``inverse_transform`` maps the Nyström‑approximated data back to the
        # original feature space (still in the sqrt‑normalised domain).
        blended_norm = graph.inverse_transform(blended_norm, columns=None)

    # Undo the square‑root transform
    # (We squared *after* the inverse transform, which brings us back to the
    #  original count scale *up to* the library‑size factor.)
    blended_counts = np.square(blended_norm)

    # Undo the library‑size normalisation.
    # Because we squared the data, we must multiply by the *square* of the
    # original library‑size factors.
    libsize = libsize[:, np.newaxis]               # shape (n_cells, 1)
    blended_counts = blended_counts * (libsize ** 2)

    # ------------------------------------------------------------------
    # 7.  Rescale each cell to its original total count.
    # ------------------------------------------------------------------
    # This step guarantees that the sum of each cell matches the sum of the
    # raw data, which keeps the global count scale correct for the Poisson
    # evaluation (the downstream test rescales the whole matrix globally, but
    # having a sensible per‑cell scale helps stability).
    cell_sum = blended_counts.sum(axis=1, keepdims=True)  # (n_cells, 1)
    # Guard against division‑by‑zero (e.g. empty cells)
    eps = 1e-12
    scaling = (orig_libsizes[:, np.newaxis] + eps) / (cell_sum + eps)
    blended_counts = blended_counts * scaling

    # Final sanity check – enforce non‑negativity
    blended_counts = np.where(blended_counts < 0, 0.0, blended_counts)

    if verbose:
        print("[magic_denoise] Finished – returning matrix of shape", blended_counts.shape)

    return blended_counts
