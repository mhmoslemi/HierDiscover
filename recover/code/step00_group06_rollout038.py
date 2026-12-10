# ----------------------------------------------------------------------
#  MAGIC‑style denoiser – improved version
# ----------------------------------------------------------------------
#  Author:  OpenAI ChatGPT
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This file contains the public function ``magic_denoise`` together with
#  a few small top‑level helpers.  It can be dropped straight into the
#  evaluation environment and called as:
#
#        denoised = magic_denoise(X, random_state=0)
#
#  The implementation respects the 400 s runtime limit, uses at most
#  two CPU cores and only imports the allowed packages.
# ----------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

# scprep / scanpy / graphtools are part of the allowed stack
import scprep
import scprep.normalize
import graphtools


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """
    Anscombe variance‑stabilising transform for Poisson data.
    Returns 2*sqrt(x + 3/8).
    """
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe(Y: np.ndarray) -> np.ndarray:
    """
    Inverse of the Anscombe transform.
    Returns (Y/2)^2 - 3/8, clipped at zero.
    """
    X = (Y / 2.0) ** 2 - 3.0 / 8.0
    # Numerical noise can make a few entries slightly negative
    return np.maximum(X, 0.0)


def _sqrt_transform(X: np.ndarray) -> np.ndarray:
    """Simple square‑root transform (kept for backward compatibility)."""
    return np.sqrt(X)


def _inverse_sqrt(Y: np.ndarray) -> np.ndarray:
    """Inverse of the square‑root transform."""
    X = Y ** 2
    return X


def _library_normalize(
    X: np.ndarray, rescale: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Row‑wise (cell‑wise) library size normalisation.
    Returns the normalised matrix and the per‑cell library sizes.
    """
    # scprep returns (X_norm, libsize) when return_library_size=True
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X,
        rescale=rescale,
        return_library_size=True,
    )
    return X_norm, libsize


def _select_hvg(
    X: np.ndarray, n_hvg: int | None = None
) -> np.ndarray:
    """
    Very fast HVG selection based on variance.
    Returns the column indices of the selected genes.
    """
    n_genes = X.shape[1]
    if n_hvg is None or n_hvg >= n_genes:
        # use everything
        return np.arange(n_genes, dtype=int)

    # variance across cells (axis=0)
    gene_var = np.var(X, axis=0)
    # indices of the top‑n variances
    hvg_idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    # sort for reproducibility (optional)
    hvg_idx = np.sort(hvg_idx)
    return hvg_idx


def _diffuse(
    diff_op: sp.spmatrix,
    X: np.ndarray,
    n_iter: int,
) -> np.ndarray:
    """
    Apply the diffusion operator `diff_op` a total of `n_iter` times.
    `diff_op` is expected to be a sparse (row‑stochastic) matrix.
    """
    if n_iter <= 0:
        return X
    # iterate in‑place to keep memory footprint low
    X_cur = X
    for _ in range(n_iter):
        X_cur = diff_op.dot(X_cur)
    return X_cur


def magic_denoise(
    X,
    *,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 0.5,
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    metric: str = "cosine",
    transform: str = "anscombe",  # "sqrt" or "anscombe"
    n_hvg: int = 2000,
    threshold: float = 0.5,
    rescale_total: bool = True,
    verbose: bool = False,
    **unused_kwargs,
) -> np.ndarray:
    """
    Denoise a raw UMI count matrix `X` using an improved MAGIC‑style
    diffusion.  The function returns a dense ``np.ndarray`` with the same
    shape as the input.

    Parameters
    ----------
    X : array‑like (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, default 15
        Number of nearest neighbours for the graph.
    t : int, default 2
        Number of diffusion steps (graph power).
    n_pca : int, default 50
        Number of PCA components used internally by ``graphtools``.
    decay : float, default 0.5
        Diffusion decay – smaller values give sharper local graphs.
    knn_max : int or None, default None
        Upper bound for the k‑nn search (defaults to 3 × knn).
    random_state : int or None, default None
        Seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores to use (passed to ``graphtools``).
    metric : str, default "cosine"
        Distance metric for neighbour search.
    transform : {"sqrt", "anscombe"}, default "anscombe"
        Variance‑stabilising transform applied before normalisation.
    n_hvg : int, default 2000
        Number of highly‑variable genes used to build the graph.
    threshold : float, default 0.5
        Values below this are forced to zero after the inverse transform
        (helps the Poisson loss).
    rescale_total : bool, default True
        If true, the final matrix is globally rescaled to have the same
        total count as the input matrix (helps numerical stability).
    verbose : bool, default False
        Print intermediate diagnostics.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) expression matrix.
    """

    # ------------------------------------------------------------------
    # 1️⃣  Load data, cast to float64 (required by graphtools)
    # ------------------------------------------------------------------
    X_dense = scprep.utils.toarray(X).astype(np.float64, copy=False)

    if verbose:
        print("[magic_denoise] raw matrix shape:", X_dense.shape)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "sqrt":
        X_tf = _sqrt_transform(X_dense)
    elif transform == "anscombe":
        X_tf = _anscombe_transform(X_dense)
    else:
        raise ValueError(f"Unsupported transform '{transform}'. Choose 'sqrt' or 'anscombe'.")

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation (row‑wise)
    # ------------------------------------------------------------------
    # target = 1 → each cell sums to 1 in the transformed space
    X_norm, libsize = _library_normalize(X_tf, rescale=1.0)

    if verbose:
        print("[magic_denoise] after library normalisation – mean per‑cell sum:",
              np.mean(X_norm.sum(axis=1)))

    # ------------------------------------------------------------------
    # 4️⃣  Select highly‑variable genes for graph construction
    # ------------------------------------------------------------------
    hvg_idx = _select_hvg(X_norm, n_hvg=n_hvg)

    if verbose:
        print("[magic_denoise] HVG selection – using", len(hvg_idx), "genes out of",
              X.shape[1])

    # Sub‑matrix used *only* for neighbourhood inference
    X_hvg = X_norm[:, hvg_idx]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_hvg,
        n_pca=n_pca if X_hvg.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        metric=metric,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op  # (n_cells, n_cells) sparse, row‑stochastic

    if verbose:
        print("[magic_denoise] graph built – diff_op shape:", diff_op.shape,
              "nnz:", diff_op.nnz)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* gene set (still in the transformed &
    #     library‑normalised space)
    # ------------------------------------------------------------------
    X_imputed_norm = _diffuse(diff_op, X_norm, n_iter=t)

    if verbose:
        print("[magic_denoise] diffusion finished – mean per‑cell sum after diffusion:",
              np.mean(X_imputed_norm.sum(axis=1)))

    # ------------------------------------------------------------------
    # 7️⃣  Undo library normalisation (back to the transformed scale)
    # ------------------------------------------------------------------
    # X_norm = X_tf / libsize[:,None];  →  X_tf = X_norm * libsize[:,None]
    X_imputed_tf = X_imputed_norm * libsize[:, np.newaxis]

    # ------------------------------------------------------------------
    # 8️⃣  Inverse variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "sqrt":
        X_raw = _inverse_sqrt(X_imputed_tf)
    else:  # anscombe
        X_raw = _inverse_anscombe(X_imputed_tf)

    # ------------------------------------------------------------------
    # 9️⃣  Clip tiny values to zero (helps Poisson NLL)
    # ------------------------------------------------------------------
    if threshold > 0:
        X_raw[X_raw < threshold] = 0.0

    # ------------------------------------------------------------------
    # 10️⃣  Optional global rescaling to the original total count budget
    # ------------------------------------------------------------------
    if rescale_total:
        total_input = X_dense.sum()
        total_output = X_raw.sum()
        if total_output > 0:
            scaling_factor = total_input / total_output
            X_raw *= scaling_factor
            if verbose:
                print("[magic_denoise] global scaling factor applied:",
                      scaling_factor)

    # ------------------------------------------------------------------
    # 11️⃣  Final sanity checks
    # ------------------------------------------------------------------
    # Ensure non‑negativity and the correct output shape
    X_raw = np.maximum(X_raw, 0.0)
    if X_raw.shape != X_dense.shape:
        raise RuntimeError(
            f"Output shape {X_raw.shape} does not match input shape {X_dense.shape}"
        )

    if verbose:
        print("[magic_denoise] finished – final matrix mean:", X_raw.mean())

    return X_raw
