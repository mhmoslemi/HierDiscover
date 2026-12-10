# --------------------------------------------------------------
#  Magic‑style denoiser with variance‑stabilising transform,
#  diffusion in PCA space and a shrink‑age mixing step.
# --------------------------------------------------------------

from __future__ import annotations

from typing import Tuple, Literal, Optional

import numpy as np
import scipy.sparse
import graphtools
import scprep
import scanpy as sc
import sklearn.metrics  # kept for type‑checking, not used directly


# ------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# ------------------------------------------------------------------

def _sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Standard √ variance‑stabilising transform."""
    return np.sqrt(mat)


def _anscombe_transform(mat: np.ndarray) -> np.ndarray:
    """
    Anscombe transform √(x + 3/8).  It is a slightly better VST for Poisson data.
    """
    return np.sqrt(mat + 3.0 / 8.0)


def _inverse_sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Inverse of the standard √ transform – simply square."""
    return np.square(mat)


def _inverse_anscombe_transform(mat: np.ndarray) -> np.ndarray:
    """Inverse of the Anscombe transform:  (√(x + 3/8))² – 3/8."""
    out = np.square(mat) - 3.0 / 8.0
    # Numerical noise may produce tiny negatives → clip
    np.maximum(out, 0.0, out=out)
    return out


def _apply_transform(
    mat: np.ndarray, transform: Literal["sqrt", "anscombe"]
) -> np.ndarray:
    """Apply the selected variance‑stabilising transform."""
    if transform == "sqrt":
        return _sqrt_transform(mat)
    elif transform == "anscombe":
        return _anscombe_transform(mat)
    else:  # pragma: no cover
        raise ValueError(f"Unsupported transform: {transform}")


def _apply_inverse_transform(
    mat: np.ndarray, transform: Literal["sqrt", "anscombe"]
) -> np.ndarray:
    """Apply the inverse of the selected transform."""
    if transform == "sqrt":
        return _inverse_sqrt_transform(mat)
    elif transform == "anscombe":
        return _inverse_anscombe_transform(mat)
    else:  # pragma: no cover
        raise ValueError(f"Unsupported transform: {transform}")


def _library_normalise(
    mat: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Row‑wise library‑size normalisation (sum → 1) and return the original
    library sizes.
    """
    norm_mat, libsize = scprep.normalize.library_size_normalize(
        mat,
        rescale=1.0,
        return_library_size=True,
    )
    return norm_mat, libsize


def _build_graph(
    X_norm: np.ndarray,
    knn: int,
    n_pca: Optional[int],
    decay: float,
    knn_max: Optional[int],
    random_state: Optional[int],
    n_jobs: int,
    verbose: bool,
) -> graphtools.Graph:
    """Construct a `graphtools.Graph` on the normalised data."""
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=1 if verbose else 0,
    )
    return graph


def _diffuse(
    graph: graphtools.Graph,
    data: np.ndarray,
    t: int,
    verbose: bool,
) -> np.ndarray:
    """Run `t` steps of diffusion on `data` using the graph's Markov operator."""
    if t <= 0:
        return data

    diff_op = graph.diff_op  # sparse transition matrix
    out = data
    for step in range(t):
        out = diff_op.dot(out)
        if verbose:
            # the sum of the matrix can be used as a lightweight sanity check
            print(
                f"[magic_denoise] diffusion step {step + 1}/{t} – "
                f"row‑sum ≈ {out.sum():.4f}"
            )
    return out


# ------------------------------------------------------------------
#  Main denoising function
# ------------------------------------------------------------------

def magic_denoise(
    X,
    *,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 2.0,
    solver: Literal["approximate", "exact"] = "approximate",
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    verbose: bool = False,
    mix: float = 0.5,
    transform: Literal["sqrt", "anscombe"] = "sqrt",
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based (MAGIC) strategy
    with a variance‑stabilising transform and a shrink‑age mixing step.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.  Can be dense or sparse.
    knn : int, default 10
        Number of nearest neighbours for the affinity graph.
    t : int, default 2
        Number of diffusion steps (i.e. power of the diffusion operator).
    n_pca : int, default 50
        Number of PCs used for neighbour search (ignored if larger than
        ``n_genes``).
    decay : float, default 2.0
        Kernel decay – larger values give a more local affinity.
    solver : {"approximate", "exact"}, default "approximate"
        Whether diffusion is performed in the reduced PCA space (fast) or on the
        full data matrix (slower but exact).
    knn_max : int or None, default None
        Upper bound for neighbours considered during graph construction.
        If ``None`` it is set to ``3 * knn``.
    random_state : int or None
        Seed for nearest‑neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by graphtools.
    verbose : bool, default False
        Print diagnostic information.
    mix : float, default 0.5
        Shrink‑age mixing coefficient.  ``0`` returns the original (no
        diffusion) matrix, ``1`` returns the fully diffused matrix.
    transform : {"sqrt", "anscombe"}, default "sqrt"
        Which variance‑stabilising transform to apply before diffusion.
    kwargs
        Additional arguments are ignored (kept for API compatibility).

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised (float) count matrix – same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 0.  Input handling
    # ------------------------------------------------------------------
    # Convert to dense float64 – required by graphtools (fast enough for PBMC)
    X_raw = scprep.utils.toarray(X).astype(np.float64)

    if verbose:
        print("[magic_denoise] raw matrix shape:", X_raw.shape)

    # Preserve the original library size (sum of raw counts per cell)
    raw_libsize = X_raw.sum(axis=1)  # shape (n_cells,)

    # ------------------------------------------------------------------
    # 1.  Variance‑stabilising transform
    # ------------------------------------------------------------------
    X_transformed = _apply_transform(X_raw, transform)

    # ------------------------------------------------------------------
    # 2.  Library‑size normalisation (row‑sum → 1) – keep the scaling factors
    # ------------------------------------------------------------------
    X_norm, sqrt_libsize = _library_normalise(X_transformed)

    # keep a copy of the *original* normalised data for the mixing step
    X_norm_original = X_norm.copy()

    if verbose:
        print(
            "[magic_denoise] after transform & lib‑size normalisation – "
            f"row‑sum ≈ {X_norm.sum(axis=1)[:5]}"
        )
        print(
            "[magic_denoise] libsize stats (sqrt‑space): min=%.4f, max=%.4f, mean=%.4f"
            % (sqrt_libsize.min(), sqrt_libsize.max(), sqrt_libsize.mean())
        )

    # ------------------------------------------------------------------
    # 3.  Build the affinity graph
    # ------------------------------------------------------------------
    # Ensure n_pca does not exceed the dimensionality of the data
    n_pca_use = n_pca if X_norm.shape[1] > n_pca else None

    graph = _build_graph(
        X_norm,
        knn=knn,
        n_pca=n_pca_use,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    if verbose:
        print("[magic_denoise] graph built – cells:", graph.n_vertices)

    # ------------------------------------------------------------------
    # 4.  Choose representation for diffusion (approximate vs exact)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # data in reduced PCA space – much faster
        diff_data = graph.data_nu
    elif solver == "exact":
        # diffusion on the full, already normalised matrix
        diff_data = graph.data
    else:  # pragma: no cover
        raise ValueError("solver must be 'approximate' or 'exact'")

    diff_data = scprep.utils.toarray(diff_data)  # dense for the matrix multiplies

    # ------------------------------------------------------------------
    # 5.  Diffusion
    # ------------------------------------------------------------------
    diffused = _diffuse(graph, diff_data, t=t, verbose=verbose)

    # ------------------------------------------------------------------
    # 6.  Map back to the original gene space (only needed for approximate)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused = graph.inverse_transform(diffused, columns=None)

    # At this point ``diffused`` lives in the *sqrt‑normalised* space
    # ------------------------------------------------------------------
    # 7.  Shrink‑age mixing between original and diffused representation
    # ------------------------------------------------------------------
    if not (0.0 <= mix <= 1.0):
        raise ValueError("mix must be between 0 and 1")
    if mix > 0.0:
        # Linear interpolation cell‑wise
        diffused = (1.0 - mix) * X_norm_original + mix * diffused

    # ------------------------------------------------------------------
    # 8.  Inverse variance‑stabilising transform
    # ------------------------------------------------------------------
    recovered = _apply_inverse_transform(diffused, transform)

    # Numerical artifacts may produce tiny negatives → clip
    np.maximum(recovered, 0.0, out=recovered)

    # ------------------------------------------------------------------
    # 9.  Rescale to the original raw library size (sum of raw counts)
    # ------------------------------------------------------------------
    # The matrix is (cells × genes); we multiply each row by the original
    # library size of that cell.
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        recovered, raw_libsize, axis=0
    )

    # ------------------------------------------------------------------
    # 10.  Final sanity check & return
    # ------------------------------------------------------------------
    if verbose:
        print(
            "[magic_denoise] final matrix stats – min: %.4f, max: %.4f, "
            "mean: %.4f, total sum: %.4f"
            % (
                denoised.min(),
                denoised.max(),
                denoised.mean(),
                denoised.sum(),
            )
        )
    # Ensure type is numpy.ndarray (scanpy/scprep utilities sometimes return
    # matrix subclasses)
    return np.asarray(denoised)


# ----------------------------------------------------------------------
#  End of file
# ----------------------------------------------------------------------
