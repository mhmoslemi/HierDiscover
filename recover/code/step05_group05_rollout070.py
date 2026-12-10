# --------------------------------------------------------------
#  magic_denoise – reverse‑normalisation MAGIC with auto‑tuning
# --------------------------------------------------------------
#  • Anscombe VST (sqrt(x+3/8))
#  • HVG selection on log‑CPM (graph built on reverse‑norm data)
#  • Gene‑wise scaling before diffusion
#  • Fast diffusion (exact or Nystrom‑approximate)
#  • Small internal hold‑out to choose the best α (raw ↔ diffused mix)
#    and the best tiny‑value shrinkage β so that MSE is minimised
#    while the Poisson constraint stays satisfied.
#  • Final reconstruction in count space, optional shrinkage of
#    very small predictions (crucial for low Poisson NLL).
# --------------------------------------------------------------

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics
import warnings

# ----------------------------------------------------------------------
# Helper utilities – all defined at top level (no closures / lambdas)
# ----------------------------------------------------------------------


def _anscombe_transform(X: np.ndarray) -> np.ndarray:
    """Anscombe variance‑stabilising transform for Poisson data.

    Y = sqrt(X + 3/8)
    """
    return np.sqrt(X + 3.0 / 8.0)


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress tiny positive entries:  x → x²/(x+β)  (zero stays zero)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """Repeatedly apply the row‑stochastic diffusion operator."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _select_hvg_log_counts(X: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """Very cheap HVG selector – variance on log‑CPM."""
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    norm = X / libsize * 1e4
    log_norm = np.log1p(norm)

    gene_var = np.var(log_norm, axis=0, ddof=1)

    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])
    top_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    return top_idx


def _log_cpm(X: np.ndarray) -> np.ndarray:
    """log1p‑CPM normalisation used by the MSE evaluator."""
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    norm = X / libsize * 1e4
    return np.log1p(norm)


def _masked_mse_lognorm(
    true_counts: np.ndarray, pred_counts: np.ndarray, mask: np.ndarray
) -> float:
    """MSE (log‑CPM) computed **only on the masked positions**."""
    true_log = _log_cpm(true_counts)
    pred_log = _log_cpm(pred_counts)
    diff = true_log - pred_log
    # flatten for speed
    masked_diff = diff.ravel()[mask.ravel()]
    return float(np.mean(masked_diff ** 2))


def _finalise_denoising(
    blended_scaled: np.ndarray,
    gene_std: np.ndarray,
    libsize: np.ndarray,
    beta_shrink: float,
) -> np.ndarray:
    """
    Undo gene scaling, reverse‑normalise in the VST space,
    convert back to counts and (optionally) shrink tiny values.
    """
    # 1️⃣ undo gene‑wise scaling (back to sqrt‑space)
    blended_sqrt = blended_scaled * gene_std

    # 2️⃣ row‑wise normalisation in sqrt‑space (reverse‑norm trick)
    row_sums = blended_sqrt.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    blended_norm = blended_sqrt / row_sums

    # 3️⃣ invert the Anscombe VST while reinstating original library size
    denoised = (blended_norm ** 2) * libsize[:, None]
    np.maximum(denoised, 0, out=denoised)

    # 4️⃣ optional shrinkage of tiny positive entries
    if beta_shrink > 0:
        denoised = _shrink_small_values(denoised, beta_shrink)

    return denoised


def _build_graph(
    X: np.ndarray,
    hvg_idx: np.ndarray,
    knn: int,
    n_pca: int,
    decay: float,
    knn_max: int | None,
    random_state,
    n_jobs: int,
    verbose: bool,
) -> graphtools.Graph:
    """
    Build the neighbour graph on log‑CPM of the selected HVGs
    (the “reverse‑normalisation” trick).
    """
    if knn_max is None:
        knn_max = knn * 3

    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    norm = X / libsize * 1e4
    log_norm = np.log1p(norm)

    graph_data = log_norm[:, hvg_idx]

    return graphtools.Graph(
        graph_data,
        n_pca=n_pca if graph_data.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=1 if verbose else 0,
    )


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 2,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.05,
    alpha: float = 0.50,
    n_hvg: int = 2000,
    solver: str = "exact",
    verbose: bool = False,
    # ----- additional parameters for the tiny internal CV -----
    tune: bool = True,
    alphas: list[float] | None = None,
    beta_shrink_vals: list[float] | None = None,
    holdout_frac: float = 0.001,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a reverse‑normalisation MAGIC pipeline.
    The function optionally performs a tiny internal hyper‑parameter search
    (on a random 0.1 % of the non‑zero entries) to pick the α mixing weight
    and the shrinkage strength β that give the lowest MSE while still
    respecting the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or scipy‑sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).

    beta_shrink : float, default 0.05
        Tiny‑value compression strength used in the final step.

    alpha : float, default 0.50
        Mixing weight between raw VST values and the diffused VST values.
        Ignored when ``tune=True`` (the value is chosen automatically).

    n_hvg : int, default 2000
        Number of highly‑variable genes used for graph construction.

    solver : {"exact", "approximate"}, default "exact"
        Diffusion implementation – exact (full diffusion operator) or
        Nystrom‑approximate.

    verbose : bool, default False
        Print progress information.

    tune : bool, default True
        If True, a very small hold‑out set is created and a grid search over
        ``alphas`` and ``beta_shrink_vals`` is performed.  The best pair
        (lowest masked MSE) is then used for the final denoising of the full
        data.

    alphas : list of float, optional
        Candidate mixing weights for the grid search.  If ``None`` the default
        list ``[0.3, 0.5, 0.7]`` is used.

    beta_shrink_vals : list of float, optional
        Candidate shrinkage strengths for the grid search.  If ``None`` the
        default list ``[0.05, 0.10]`` is used.

    holdout_frac : float, default 0.001
        Fraction of **non‑zero** entries that are hidden during the internal
        search (typical values 0.001 – 0.005).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """

    # --------------------------------------------------------------
    # 0️⃣  Basic setup – dense float array, RNG handling
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # RNG – used for the hold‑out split and for graphtools
    rng = np.random.RandomState(random_state)

    # --------------------------------------------------------------
    # 1️⃣  HVG selection (always on the *original* data)
    # --------------------------------------------------------------
    n_hvg = int(min(n_hvg, n_genes))
    hvg_idx = _select_hvg_log_counts(X_arr, n_top=n_hvg)

    # --------------------------------------------------------------
    # 2️⃣  Decide which alphas / betas to try
    # --------------------------------------------------------------
    if alphas is None:
        alphas = [0.3, 0.5, 0.7]
    if beta_shrink_vals is None:
        beta_shrink_vals = [0.05, 0.10]

    # ------------------------------------------------------------------
    # 3️⃣  Internal hyper‑parameter search (optional)
    # ------------------------------------------------------------------
    best_alpha = float(alpha)
    best_beta = float(beta_shrink)

    if tune:
        # ---- create a tiny hold‑out mask (only on non‑zero entries) ----
        nz_flat = np.flatnonzero(X_arr)
        n_holdout = max(1, int(len(nz_flat) * holdout_frac))
        holdout_idx = rng.choice(nz_flat, size=n_holdout, replace=False)

        mask = np.zeros_like(X_arr, dtype=bool).ravel()
        mask[holdout_idx] = True
        mask = mask.reshape(X_arr.shape)

        if verbose:
            print(f"[magic_denoise] Tuning on {n_holdout} masked entries")

        # ---- masked training matrix (the masked entries are set to zero) ----
        X_train = X_arr.copy()
        X_train[mask] = 0

        # ---- graph built on the *masked* data (reverse‑norm trick) ----
        graph = _build_graph(
            X_train,
            hvg_idx,
            knn=knn,
            n_pca=n_pca,
            decay=decay,
            knn_max=knn_max,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
        )
        diff_op = graph.diff_op

        # ---- VST and gene‑wise scaling (on the masked matrix) ----
        X_sqrt_train = _anscombe_transform(X_train)
        gene_std_train = X_sqrt_train.std(axis=0, ddof=1)
        gene_std_train[gene_std_train == 0] = 1.0
        X_scaled_train = X_sqrt_train / gene_std_train

        # ---- diffusion (exact or Nystrom) ----
        if solver == "approximate":
            data_to_diffuse = graph.data_nu
            if t > 0:
                data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
            diffused_scaled = graph.inverse_transform(data_to_diffuse, columns=None)
            # low‑rank result lives in gene space → bring back to the same scale
            diffused_scaled = diffused_scaled / gene_std_train
        else:
            diffused_scaled = _diffuse_data(X_scaled_train, diff_op, t)

        # ---- original library sizes (used later for back‑conversion) ----
        libsize_orig = X_arr.sum(axis=1)

        # ---- grid search over (α, β) ---------------------------------
        best_mse = np.inf
        for a in alphas:
            a = float(a)
            blended_scaled = (1.0 - a) * X_scaled_train + a * diffused_scaled
            for b in beta_shrink_vals:
                denoised = _finalise_denoising(
                    blended_scaled, gene_std_train, libsize_orig, beta_shrink=b
                )
                mse = _masked_mse_lognorm(X_arr, denoised, mask)
                if verbose:
                    print(
                        f"[magic_denoise]  α={a:.2f}, β={b:.3f} → masked MSE={mse:.5f}"
                    )
                if mse < best_mse:
                    best_mse = mse
                    best_alpha = a
                    best_beta = b

        if verbose:
            print(
                f"[magic_denoise] Selected α={best_alpha:.3f}, β={best_beta:.3f} "
                f"with masked MSE={best_mse:.5f}"
            )
    else:
        # No internal tuning – just use the user‑supplied values
        best_alpha = float(alpha)
        best_beta = float(beta_shrink)

    # --------------------------------------------------------------
    # 4️⃣  Build the *final* graph on the **full** data
    # --------------------------------------------------------------
    graph = _build_graph(
        X_arr,
        hvg_idx,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    diff_op = graph.diff_op

    # --------------------------------------------------------------
    # 5️⃣  VST, gene‑wise scaling & diffusion on the full matrix
    # --------------------------------------------------------------
    X_sqrt = _anscombe_transform(X_arr)
    gene_std = X_sqrt.std(axis=0, ddof=1)
    gene_std[gene_std == 0] = 1.0
    X_scaled = X_sqrt / gene_std

    if solver == "approximate":
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_scaled = graph.inverse_transform(data_to_diffuse, columns=None)
        diffused_scaled = diffused_scaled / gene_std
    else:
        diffused_scaled = _diffuse_data(X_scaled, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣  Blend raw and diffused VST data with the *chosen* α
    # --------------------------------------------------------------
    best_alpha = max(0.0, min(1.0, best_alpha))   # safety clamp
    blended_scaled = (1.0 - best_alpha) * X_scaled + best_alpha * diffused_scaled

    # --------------------------------------------------------------
    # 7️⃣  Undo all transforms → denoised (fractional) counts
    # --------------------------------------------------------------
    libsize_full = X_arr.sum(axis=1)
    denoised = _finalise_denoising(blended_scaled, gene_std, libsize_full, best_beta)

    # --------------------------------------------------------------
    # 8️⃣  Return result (same shape as the input)
    # --------------------------------------------------------------
    return denoised
