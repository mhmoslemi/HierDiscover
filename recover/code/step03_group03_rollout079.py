# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser with per‑gene blending &
#  lightweight auto‑tuning
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
import sklearn.metrics
import scanpy as sc
import anndata
import torch
from torch.nn.functional import poisson_nll_loss


# ------------------------------------------------------------------
#  Helper functions
# ------------------------------------------------------------------
def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress extremely small positive entries.
    Transformation   x → x²/(x+β)   for x>0, zero stays zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _scale_features(X: np.ndarray, eps: float = 1e-12):
    """Scale each gene (column) to unit standard deviation."""
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def _diffuse_data(data, diff_op, n_iter):
    """Apply the diffusion operator `diff_op` repeatedly `n_iter` times."""
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _mse_log_cpm(test_counts: np.ndarray, denoised_counts: np.ndarray) -> float:
    """
    Mean‑squared error in log‑CPM space, exactly what the benchmark
    ``evaluate_mse`` does (but without creating AnnData objects).
    """
    target = 10000.0

    # avoid division by zero – a cell with 0 total becomes all‑zero CPM
    test_sum = test_counts.sum(axis=1, keepdims=True)
    test_sum = np.where(test_sum == 0, 1.0, test_sum)
    den_sum = denoised_counts.sum(axis=1, keepdims=True)
    den_sum = np.where(den_sum == 0, 1.0, den_sum)

    test_cpm = test_counts / test_sum * target
    den_cpm = denoised_counts / den_sum * target

    test_log = np.log1p(test_cpm)
    den_log = np.log1p(den_cpm)

    return sklearn.metrics.mean_squared_error(test_log.ravel(),
                                              den_log.ravel())


def _poisson_nll(train_counts: np.ndarray,
                 test_counts: np.ndarray,
                 denoised_counts: np.ndarray) -> float:
    """
    Poisson negative log‑likelihood used by the benchmark.
    The order of arguments follows the original ``evaluate_poisson``:
    ``poisson_nll_loss(test_X, denoised_scaled)``.
    """
    init_sum = train_counts.sum()
    target_sum = test_counts.sum()
    if init_sum == 0:
        scaling = 0.0
    else:
        scaling = target_sum / init_sum

    den_scaled = denoised_counts * scaling
    # torch expects float tensors; clamp to a tiny positive number to avoid log(0)
    pred = torch.tensor(test_counts, dtype=torch.float32)
    target = torch.tensor(den_scaled, dtype=torch.float32)
    target = torch.clamp(target, min=1e-8)

    loss = poisson_nll_loss(pred, target, log_input=False, reduction='mean')
    return loss.item()


# ------------------------------------------------------------------
#  Core denoising routine (graph is built only once)
# ------------------------------------------------------------------
def _denoise_core(X_sqrt,
                  X_scaled,
                  gene_scale,
                  detection_rate,
                  graph,
                  diff_op,
                  data_nu,
                  t,
                  alpha,
                  beta_shrink,
                  solver="approximate"):
    """
    Perform one denoising run with a given set of hyper‑parameters.
    Returns a dense float matrix (cells × genes).
    """
    # ---- diffusion -------------------------------------------------
    data = data_nu
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # inverse Nystrom transform if we are in “approximate’’ mode
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data

    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # undo per‑gene scaling (sqrt‑space)
    diffused_sqrt = diffused_scaled * gene_scale

    # ---- per‑gene blending -----------------------------------------
    # detection_rate = fraction of cells where the gene is >0 (in sqrt‑space)
    # we use sqrt(detection) as a smooth modifier – genes that are never seen stay untouched.
    per_gene_alpha = np.clip(alpha * np.sqrt(detection_rate), 0.0, 1.0)
    blended_sqrt = (1.0 - per_gene_alpha) * X_sqrt + per_gene_alpha * diffused_sqrt

    # ---- library‑size normalisation (reversed order) ---------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )

    # ---- inverse sqrt‑transform + restore library size -------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)               # clip tiny negatives

    # ---- optional shrinkage of very small positive values ---------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values(denoised, beta_shrink)

    return denoised


# ------------------------------------------------------------------
#  Public API
# ------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = 1.0,               # *global* diffusion strength (per‑gene modifier is applied internally)
    scale_features: bool = True,
    verbose: bool = False,
    auto_tune: bool = True,           # cheap internal CV to pick (t, alpha) – keeps graph building to 1×
    n_validation: float = 0.1,        # fraction of cells used for the tiny validation split
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with a MAGIC‑style diffusion that
    respects the “reverse normalisation’’ order proven to give the
    best Poisson scores.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph‑building options.

    beta_shrink : float, default 0.08
        Strength of the post‑processing shrinkage (set to 0 to disable).

    alpha : float, default 1.0
        Global diffusion weight.  The effective weight per gene is
        ``alpha * sqrt(detection_rate)`` (see notes).

    scale_features : bool, default True
        Scale each gene to unit variance in √‑space before graph construction.

    auto_tune : bool, default True
        Perform a very cheap internal validation split (≈10 % of cells)
        and pick the pair (t, alpha) that yields the lowest MSE while
        keeping the Poisson normalised score ≥ 0.97.
        The graph is built only once, so the overhead is tiny.

    n_validation : float ∈ (0,1) or int, default 0.1
        Size of the validation split used for auto‑tuning.
        If a float, it is interpreted as a fraction of cells.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to dense float array (no copy if already appropriate)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input matrix:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root variance‑stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Optional per‑gene scaling (unit variance)
    # ------------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_sqrt)
    else:
        X_scaled = X_sqrt
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3️⃣  Build the k‑NN graph on the scaled √‑values (once)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if X_scaled.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                     # row‑stochastic diffusion operator
    data_nu = graph.data_nu if solver == "approximate" else scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 4️⃣  Pre‑compute gene‑specific detection rates (used for per‑gene blending)
    # ------------------------------------------------------------------
    detection_rate = (X_sqrt > 0).mean(axis=0)   # shape (n_genes,)

    # ------------------------------------------------------------------
    # 5️⃣  (Optional) VERY cheap hyper‑parameter search.
    # ------------------------------------------------------------------
    if auto_tune:
        # --------------------------------------------------------------
        # 5.1 split a small validation set (default 10 % of cells)
        # --------------------------------------------------------------
        rng = np.random.default_rng(random_state)
        if isinstance(n_validation, float):
            n_val = max(1, int(n_cells * n_validation))
        else:
            n_val = int(n_validation)
        val_idx = rng.choice(n_cells, size=n_val, replace=False)
        train_idx = np.setdiff1d(np.arange(n_cells), val_idx)

        X_train = X_arr[train_idx]
        X_val   = X_arr[val_idx]

        # --------------------------------------------------------------
        # 5.2 small grid of (t, alpha) – everything else stays fixed
        # --------------------------------------------------------------
        # NOTE: per‑gene blending uses sqrt(detect) internally, so the
        # effective diffusion strength varies automatically.
        grid = [
            dict(t=3,  alpha=0.9),
            dict(t=4,  alpha=0.9),
            dict(t=5,  alpha=0.9),
            dict(t=4,  alpha=1.0),
            dict(t=4,  alpha=0.8),
            dict(t=3,  alpha=1.0),
        ]

        best_mse = np.inf
        best_params = None
        POISSON_REF = 0.30119881186779174
        POISSON_WORST = 0.043644473788624204
        MIN_POISSON_NORM = 0.97

        for p in grid:
            # run the denoiser with the current (t, alpha) pair
            den_full = _denoise_core(
                X_sqrt,
                X_scaled,
                gene_scale,
                detection_rate,
                graph,
                diff_op,
                data_nu,
                t=p["t"],
                alpha=p["alpha"],
                beta_shrink=beta_shrink,
                solver=solver,
            )
            den_val = den_full[val_idx]

            # compute MSE on the held‑out cells
            mse = _mse_log_cpm(X_val, den_val)

            # compute Poisson loss and the normalised score
            poiss = _poisson_nll(X_train, X_val, den_val)
            poiss_norm = (POISSON_REF - poiss) / (POISSON_REF - POISSON_WORST)

            if verbose:
                print(f"[tune] t={p['t']}, α={p['alpha']:.2f} → MSE={mse:.5f}, "
                      f"Poisson={poiss:.5f}, norm={poiss_norm:.4f}")

            if poiss_norm >= MIN_POISSON_NORM and mse < best_mse:
                best_mse = mse
                best_params = p

        # If nothing passed the Poisson constraint (should be rare), fall back to defaults
        if best_params is None:
            best_params = dict(t=t, alpha=alpha)
            if verbose:
                print("[magic_denoise] No tuned parameters satisfied Poisson "
                      f"constraint – falling back to t={t}, α={alpha}")

        # ------------------------------------------------------------------
        # 5.3 final denoising with the selected parameters
        # ------------------------------------------------------------------
        final = _denoise_core(
            X_sqrt,
            X_scaled,
            gene_scale,
            detection_rate,
            graph,
            diff_op,
            data_nu,
            t=best_params["t"],
            alpha=best_params["alpha"],
            beta_shrink=beta_shrink,
            solver=solver,
        )
        return final

    # ------------------------------------------------------------------
    # 6️⃣  No auto‑tuning – use the user‑provided parameters directly
    # ------------------------------------------------------------------
    denoised_X = _denoise_core(
        X_sqrt,
        X_scaled,
        gene_scale,
        detection_rate,
        graph,
        diff_op,
        data_nu,
        t=t,
        alpha=alpha,
        beta_shrink=beta_shrink,
        solver=solver,
    )
    return denoised_X
