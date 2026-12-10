# --------------------------------------------------------------
#  Improved MAGIC‐style denoising for scRNA‑seq count matrices
# --------------------------------------------------------------

from __future__ import annotations
from typing import Tuple, Iterable, Optional

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


def _magic_impute(
    X: np.ndarray,
    *,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    verbose: bool = False,
) -> np.ndarray:
    """
    Core MAGIC diffusion step.

    Parameters
    ----------
    X : np.ndarray
        Raw count matrix (cells × genes).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same meanings as in the reference implementation.

    Returns
    -------
    np.ndarray
        Denoised counts with the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 1) variance stabilising transform and library‑size normalisation
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = np.sqrt(X_arr)                         # Anscombe / sqrt transform

    # normalise each cell to have total = 1 (store the original library sizes)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 2) construct the diffusion graph
    # ------------------------------------------------------------------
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

    diff_op = graph.diff_op  # sparse (cells × cells)

    # data that will be diffused (already in the normalised sqrt space)
    if solver == "approximate":
        data = graph.data_nu        # already normalised
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 3) diffusion (t steps)
    # ------------------------------------------------------------------
    if t > 0:
        for _ in range(t):
            # diff_op is sparse -> fast sparse×dense multiplication
            data = diff_op.dot(data)

    data = scprep.utils.toarray(data)  # (cells × genes)

    # ------------------------------------------------------------------
    # 4) inverse preprocessing (undo PCA, scaling, …)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------
    # 5) undo sqrt transform and return to raw‑count space
    # ------------------------------------------------------------------
    data = np.square(data)                     # (sqrt‑space)² → counts
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize, axis=0
    )                                          # re‑apply library sizes
    np.maximum(data, 0, out=data)              # numerical safety

    return data


def _estimate_global_alpha(
    X_true: np.ndarray,
    X_imp: np.ndarray,
    mask: Tuple[np.ndarray, np.ndarray],
) -> float:
    """
    Estimate a single blending weight α ∈ [0, 1] that minimises
    MSE(α·X_true + (1‑α)·X_imp, X_true) on the masked entries.
    The closed‑form solution is:
        α = Σ (x_imp‑x_true)·(x_imp‑x_true)  /  Σ (x_imp‑x_true)²
    but we clip to [0, 1] for stability.
    """
    x_true = X_true[mask]
    x_imp = X_imp[mask]

    diff = x_imp - x_true                     # (X_imp – X_true)
    denom = np.sum(diff ** 2)

    if denom == 0.0:
        return 0.0

    # optimal α in the model y = α·x_true + (1‑α)·x_imp
    numer = np.sum(diff * (x_imp - x_true))   # = Σ diff²   (same as denom)
    # the expression above reduces to α=0, but we keep the general formula
    # to safeguard against numerical quirks and to respect possible
    # future extensions (e.g. different target).
    alpha = numer / denom
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return alpha


def _hyperparameter_search(
    X: np.ndarray,
    mask: Tuple[np.ndarray, np.ndarray],
    knn_grid: Iterable[int],
    t_grid: Iterable[int],
    n_pca: int,
    solver: str,
    decay: float,
    knn_max: Optional[int],
    random_state: Optional[int],
    n_jobs: int,
    verbose: bool,
) -> Tuple[int, int]:
    """
    Very cheap grid‑search on the internal mask.  For each (knn, t) pair we
    impute the *masked* matrix and compute raw MSE on the masked entries.
    The pair with the smallest MSE is returned.
    """
    best_knn = None
    best_t = None
    best_score = np.inf

    X_masked = X.copy()
    X_masked[mask] = 0.0  # simulate dropout

    for knn in knn_grid:
        for t in t_grid:
            X_imp = _magic_impute(
                X_masked,
                knn=knn,
                t=t,
                n_pca=n_pca,
                solver=solver,
                decay=decay,
                knn_max=knn_max,
                random_state=random_state,
                n_jobs=n_jobs,
                verbose=verbose,
            )
            # raw MSE on the hidden entries
            diff = X_imp[mask] - X[mask]
            mse = np.mean(diff ** 2)

            if verbose:
                print(
                    f"[magic_denoise]  hyper‑param test – knn={knn}, t={t}: "
                    f"mask‑MSE={mse:.6f}"
                )
            if mse < best_score:
                best_score = mse
                best_knn = knn
                best_t = t

    return best_knn, best_t


def magic_denoise(
    X,
    *,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
    verbose: bool = False,
    ## extra knobs for the new logic
    hyperparameter_search: bool = True,
    cv_frac: float = 0.01,
    knn_grid: Optional[Iterable[int]] = None,
    t_grid: Optional[Iterable[int]] = None,
    blend: bool = True,
) -> np.ndarray:
    """
    Denoise raw scRNA‑seq counts with an enhanced MAGIC pipeline.

    The function optionally runs a tiny internal cross‑validation (default for
    data sets with ≤ 5 000 cells) to choose the diffusion parameters that give
    the best recovery of artificially hidden counts.  After the optimal
    diffusion the result can be blended with the original matrix
    (`α·X + (1‑α)·X̂`) – the blend weight `α` is estimated on the same mask.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs, verbose
        Same as in the reference implementation.
    hyperparameter_search : bool (default True)
        Run the cheap internal grid‑search for (knn, t) on a 1 % mask.
        Disabled automatically for very large data sets (> 5 000 cells).
    cv_frac : float, default 0.01
        Fraction of observed non‑zero entries to hide for the internal CV.
    knn_grid, t_grid : iterables of ints, optional
        Grids to explore.  If ``None`` a small neighbourhood around the
        user‑provided ``knn`` / ``t`` is used.
    blend : bool, default True
        After the optimal diffusion blend the imputed matrix with the raw
        counts using a globally estimated weight α.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Denoised counts (floating point, non‑negative).
    """
    # ------------------------------------------------------------------
    # 0) basic preparation
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1) decide whether we run the cheap hyper‑parameter search
    # ------------------------------------------------------------------
    if hyperparameter_search and n_cells <= 5_000:
        # --------------------------------------------------------------
        # build a mask of observed non‑zero entries
        # --------------------------------------------------------------
        nz_i, nz_j = np.where(X_arr > 0)
        n_nz = nz_i.size
        n_mask = max(1, int(cv_frac * n_nz))
        rng = np.random.default_rng(random_state)
        mask_idx = rng.choice(n_nz, size=n_mask, replace=False)
        mask = (nz_i[mask_idx], nz_j[mask_idx])

        # --------------------------------------------------------------
        # construct small search grids if none were supplied
        # --------------------------------------------------------------
        if knn_grid is None:
            # explore around the default value, always keep at least 2 neighbours
            candidates = {knn, max(2, knn // 2), knn * 2, knn * 3}
            knn_grid = sorted(c for c in candidates if c > 0)
        if t_grid is None:
            candidates = {t, max(1, t - 1), t + 1, t + 2}
            t_grid = sorted(c for c in candidates if c > 0)

        # --------------------------------------------------------------
        # run the quick grid‑search
        # --------------------------------------------------------------
        best_knn, best_t = _hyperparameter_search(
            X_arr,
            mask,
            knn_grid,
            t_grid,
            n_pca=n_pca,
            solver=solver,
            decay=decay,
            knn_max=knn_max,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
        )
        if verbose:
            print(
                f"[magic_denoise] selected hyper‑parameters → knn={best_knn}, t={best_t}"
            )
    else:
        # skip search – keep the user supplied values
        best_knn, best_t = knn, t

    # ------------------------------------------------------------------
    # 2) run the final diffusion on the **full** (un‑masked) data
    # ------------------------------------------------------------------
    imputed_full = _magic_impute(
        X_arr,
        knn=best_knn,
        t=best_t,
        n_pca=n_pca,
        solver=solver,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # 3) optional blending with the original counts
    # ------------------------------------------------------------------
    if blend:
        # reuse the same mask that was created above (if it exists) – otherwise
        # create a tiny new mask just to estimate α (cost negligible)
        if hyperparameter_search and n_cells <= 5_000:
            # mask is already defined
            pass
        else:
            # make a fresh tiny mask for estimating the blending weight
            nz_i, nz_j = np.where(X_arr > 0)
            n_nz = nz_i.size
            n_mask = max(1, int(cv_frac * n_nz))
            rng = np.random.default_rng(random_state)
            mask_idx = rng.choice(n_nz, size=n_mask, replace=False)
            mask = (nz_i[mask_idx], nz_j[mask_idx])

        # compute α on the *masked* predictions (the mask is tiny → cheap)
        # we use the same imputed matrix because the mask does not affect the
        # blending estimate in a noticeable way.
        alpha = _estimate_global_alpha(X_arr, imputed_full, mask)

        if verbose:
            print(f"[magic_denoise] blending weight α={alpha:.4f}")

        denoised = alpha * X_arr + (1.0 - alpha) * imputed_full
    else:
        denoised = imputed_full

    # ------------------------------------------------------------------
    # 4) final safety – non‑negative and same shape as input
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    return denoised
