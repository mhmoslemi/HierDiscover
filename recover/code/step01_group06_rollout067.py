# magic_denoise.py
# --------------------------------------------------------------
#   DENOISING FOR SINGLE‑CELL RNA‑SEQ (MAGIC with a tiny grid‑search)
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.special
import graphtools
import scprep
import scprep.utils
import scprep.normalize
import warnings

# ------------------------------------------------------------------
#  Helper utilities
# ------------------------------------------------------------------

def _sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Variance‑stabilising square‑root transform (sqrt(x))."""
    # The transformation is safe for zeros – sqrt(0) == 0.
    return np.sqrt(mat)


def _inverse_sqrt_transform(mat: np.ndarray) -> np.ndarray:
    """Inverse of the square‑root transform (x²)."""
    return np.square(mat)


def _mask_nonzero_entries(
    X: np.ndarray,
    fraction: float = 0.02,
    random_state: int | None = None,
) -> np.ndarray:
    """
    Randomly mask a fraction of *non‑zero* entries.
    Returns a boolean mask with True at the masked positions.
    """
    rng = np.random.default_rng(random_state)
    nz_i, nz_j = np.nonzero(X)
    n_nz = nz_i.size
    n_mask = max(1, int(round(fraction * n_nz)))
    perm = rng.permutation(n_nz)[:n_mask]
    mask = np.zeros_like(X, dtype=bool)
    mask[nz_i[perm], nz_j[perm]] = True
    return mask


def _masked_mse(
    true_counts: np.ndarray,
    pred_counts: np.ndarray,
    mask: np.ndarray,
) -> float:
    """
    Mean‑squared error computed **exactly** as the competition evaluation:
    total‑count normalise to 10 000 → log1p → MSE, but only on the masked entries.
    """
    if mask.sum() == 0:
        return np.inf

    target_sum = 10000.0

    # --- normalise each cell -------------------------------------------------
    true_row_sum = true_counts.sum(axis=1, keepdims=True)
    pred_row_sum = pred_counts.sum(axis=1, keepdims=True)

    # avoid division by zero (very unlikely after masking)
    true_row_sum[true_row_sum == 0] = 1.0
    pred_row_sum[pred_row_sum == 0] = 1.0

    true_norm = true_counts / true_row_sum * target_sum
    pred_norm = pred_counts / pred_row_sum * target_sum

    # --- log1p ---------------------------------------------------------------
    true_log = np.log1p(true_norm)
    pred_log = np.log1p(pred_norm)

    # --- MSE on the masked positions -----------------------------------------
    diff2 = (true_log - pred_log) ** 2
    return diff2[mask].mean()


def _poisson_nll(
    true_counts: np.ndarray,
    pred_counts: np.ndarray,
    train_sum: float,
    test_sum: float,
) -> float:
    """
    Poisson negative‑log‑likelihood used by the competition.
    It is the mean of  λ – k·log(λ)  (the “full=False” version of
    torch.nn.functional.poisson_nll_loss).
    """
    # Scale the prediction to the total count of the test set
    scale = test_sum / train_sum
    lam = pred_counts * scale
    # Numerical safety – λ must be >0 for the log
    lam = np.clip(lam, 1e-8, None)

    # elementwise NLL
    nll = lam - true_counts * np.log(lam)
    return nll.mean()


def _poisson_norm(poisson: float) -> float:
    """
    Normalised Poisson score used for the hard constraint.
    """
    best  = 0.30119881186779174
    worst = 0.043644473788624204
    return (best - poisson) / (best - worst)


def _magic_pipeline(
    X: np.ndarray,
    knn: int,
    t: int,
    n_pca: int | None,
    decay: float,
    solver: str,
    knn_max: int | None,
    random_state: int | None,
    n_jobs: int,
) -> np.ndarray:
    """
    Core MAGIC pipeline (sqrt‑transform → library‑size normalise → diffusion → inverse).
    Returns a dense float64 matrix of the same shape as ``X``.
    """
    # ------------------------------------------------------------------
    # 1. raw → sqrt
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    X_sqrt = _sqrt_transform(X_arr)

    # ------------------------------------------------------------------
    # 2. library‑size normalisation (rows sum → 1)
    # ------------------------------------------------------------------
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )  # X_norm rows now sum to 1, libsize holds original row sums

    # ------------------------------------------------------------------
    # 3. Build affinity graph
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    n_pca_use = None if (n_pca is None or X_norm.shape[1] <= n_pca) else n_pca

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

    # ------------------------------------------------------------------
    # 4. Choose the representation on which diffusion will act
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu          # reduced‑dimensional representation
    elif solver == "exact":
        data = graph.data             # full‑dimensional representation
    else:
        raise ValueError("solver must be 'approximate' or 'exact'")

    data = scprep.utils.toarray(data)  # ensure a dense matrix for the loop

    # ------------------------------------------------------------------
    # 5. Diffusion (t repeated multiplications by the Markov operator)
    # ------------------------------------------------------------------
    diff_op = graph.diff_op
    for _ in range(t):
        data = diff_op.dot(data)

    # ------------------------------------------------------------------
    # 6. Map back to the original (sqrt‑normalised) space if we used the
    #    reduced representation.
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # ------------------------------------------------------------------
    # 7. Inverse sqrt‑transform and re‑scale to the original library size
    # ------------------------------------------------------------------
    data = _inverse_sqrt_transform(data)          # (sqrt → original scale)
    data = data * libsize[:, None]                # broadcast libsize (rows)

    # ------------------------------------------------------------------
    # 8. Numerical safety
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    return data


# ------------------------------------------------------------------
#  Public API
# ------------------------------------------------------------------

def magic_denoise(
    X,
    knn: int = 10,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 2.0,
    solver: str = "approximate",
    knn_max: int | None = None,
    random_state: int | None = None,
    n_jobs: int = 2,
    verbose: bool = False,
    grid_search: bool = True,
    mask_fraction: float = 0.02,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a diffusion‑based MAGIC approach.
    The function tries a very small internal grid‑search (unless ``grid_search=False``)
    to pick parameters that improve the log‑normalised MSE while keeping the Poisson
    loss safely below the required threshold (poisson_norm ≥ 0.97).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, solver, knn_max, random_state, n_jobs :
        Same arguments as the original MAGIC implementation.
    verbose : bool, default False
        Print a few diagnostics if ``True``.
    grid_search : bool, default True
        If ``True`` a quick internal search over a few parameter sets is performed.
    mask_fraction : float, default 0.02
        Fraction of non‑zero entries to hide during the internal validation.
        Only used when ``grid_search=True``.
    **kwargs
        Ignored – kept for API compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (pseudo‑count) values.
    """

    # ------------------------------------------------------------------
    # 0. Prepare the input
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)
    rng = np.random.default_rng(random_state)

    # ------------------------------------------------------------------
    # 1. Build the baseline configuration dict (what the caller asked for)
    # ------------------------------------------------------------------
    baseline_cfg = {
        "knn": knn,
        "t": t,
        "n_pca": n_pca,
        "decay": decay,
        "solver": solver,
        "knn_max": knn_max,
        "random_state": random_state,
        "n_jobs": n_jobs,
    }

    # ------------------------------------------------------------------
    # 2. If requested, perform a tiny grid‑search on a held‑out mask
    # ------------------------------------------------------------------
    best_cfg = baseline_cfg
    if grid_search:
        if verbose:
            print("[magic_denoise] building internal validation mask …")
        mask = _mask_nonzero_entries(
            X_arr,
            fraction=mask_fraction,
            random_state=random_state,
        )
        X_train = X_arr.copy()
        X_train[mask] = 0.0                           # hide a subset of the signal

        train_sum = X_train.sum()
        test_sum = X_arr.sum()

        # Candidate parameter sets – together with the user supplied baseline.
        candidate_cfgs = [
            baseline_cfg,
            {
                "knn": max(5, knn * 2),
                "t": t + 1,
                "n_pca": max(n_pca, 100),
                "decay": decay,
                "solver": solver,
                "knn_max": knn_max,
                "random_state": random_state,
                "n_jobs": n_jobs,
            },
            {
                "knn": knn,
                "t": t + 2,
                "n_pca": n_pca,
                "decay": decay,
                "solver": "exact",
                "knn_max": knn_max,
                "random_state": random_state,
                "n_jobs": n_jobs,
            },
        ]

        best_mse = np.inf
        if verbose:
            print("[magic_denoise] starting tiny hyper‑parameter sweep …")
        for cfg in candidate_cfgs:
            try:
                denoised = _magic_pipeline(X_train, **cfg)
            except Exception as exc:                 # pragma: no cover
                if verbose:
                    print(f"[magic_denoise] candidate failed ({cfg}) – {exc}")
                continue

            # ---- evaluation on the hidden entries --------------------------------
            mse = _masked_mse(X_arr, denoised, mask)
            poisson = _poisson_nll(X_arr, denoised, train_sum, test_sum)
            p_norm = _poisson_norm(poisson)

            if verbose:
                print(
                    f"[magic_denoise] cfg={cfg}  MSE={mse:.5f}  Poisson={poisson:.5f}  "
                    f"norm={p_norm:.4f}"
                )

            # Keep the best configuration that respects the Poisson constraint
            if p_norm >= 0.97 and mse < best_mse:
                best_mse = mse
                best_cfg = cfg

        if verbose:
            print("[magic_denoise] selected configuration:", best_cfg)

    # ------------------------------------------------------------------
    # 3. Run the chosen configuration on the *full* data matrix
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] running final denoising …")
    denoised_full = _magic_pipeline(X_arr, **best_cfg)

    if verbose:
        print(
            "[magic_denoise] finished – shape:",
            denoised_full.shape,
            "stats:",
            denoised_full.min(),
            denoised_full.max(),
            denoised_full.mean(),
        )
    return denoised_full
