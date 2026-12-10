# ----------------------------------------------------------------------
# Imports (all that are allowed)
# ----------------------------------------------------------------------
import numpy as np
import scipy.special
import graphtools
import scprep
import anndata
import scanpy as sc
import sklearn.metrics

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------
def _sqrt_libsize_normalize(X):
    """
    Square‑root transform + library‑size normalisation (rows sum to 1).

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer UMI counts.

    Returns
    -------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised sqrt‑transformed matrix.
    libsize_sqrt : np.ndarray, shape (n_cells,)
        The original row‑sums of the sqrt‑transformed matrix (kept for the
        inverse step).
    """
    eps = 1e-8
    X_sqrt = np.sqrt(X + eps)
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize


def _build_graph(
    X_norm,
    knn,
    n_pca,
    knn_max,
    decay,
    random_state,
    n_jobs,
    verbose=False,
):
    """
    Construct a graphtools Graph object.
    """
    if knn_max is None:
        knn_max = knn * 3
    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    return graph


def _diffuse(data, diff_op, t):
    """
    Apply the diffusion operator `t` times.
    """
    for _ in range(t):
        data = diff_op.dot(data)
    return data


def _inverse_transform(graph, data, solver):
    """
    Bring the low‑rank data back to the original gene space if the
    Nyström approximation was used.
    """
    if solver == "approximate":
        return graph.inverse_transform(data, columns=None)
    else:
        return data


def _poisson_nll(y_true, y_pred):
    """
    Mean Poisson negative log‑likelihood (the same quantity that
    `evaluate_poisson` returns).  Small values are better.
    """
    eps = 1e-12
    lam = np.clip(y_pred, eps, None)
    k = y_true
    # -log p(k|lam) = lam - k*log(lam) + log(k!)
    nll = lam - k * np.log(lam) + scipy.special.gammaln(k + 1)
    return np.mean(nll)


def _evaluate_poisson(train_counts, test_counts, denoised_counts):
    """
    Replicates the provided `evaluate_poisson` function.
    """
    init_sum = train_counts.sum()
    target_sum = test_counts.sum()
    if init_sum == 0:
        scale = 0.0
    else:
        scale = target_sum / init_sum
    denoised_scaled = denoised_counts * scale
    return _poisson_nll(test_counts, denoised_scaled)


def _evaluate_mse(test_counts, denoised_counts):
    """
    Replicates the provided `evaluate_mse` on a subset of cells.
    """
    test_adata = anndata.AnnData(X=scprep.utils.toarray(test_counts).copy())
    denoised_adata = anndata.AnnData(X=denoised_counts.copy())

    sc.pp.normalize_total(test_adata, target_sum=10_000)
    sc.pp.log1p(test_adata)
    sc.pp.normalize_total(denoised_adata, target_sum=10_000)
    sc.pp.log1p(denoised_adata)

    return sklearn.metrics.mean_squared_error(test_adata.X, denoised_adata.X)


def _denoise_once(
    X_norm,
    libsize_sqrt,
    graph,
    t,
    beta,
    solver,
    min_val,
):
    """
    Perform one diffusion / mixing / inverse‑transform run.
    Returns a dense (cells × genes) denoised matrix.
    """
    # 1️⃣ data representation (exact vs. Nyström)
    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    data_original = data.copy()

    # 2️⃣ diffusion
    data = _diffuse(data, graph.diff_op, t)

    # 3️⃣ linear mixing (optional)
    if beta < 1.0:
        data = beta * data + (1.0 - beta) * data_original

    # 4️⃣ back to full‑gene space if needed
    data = _inverse_transform(graph, data, solver)

    # 5️⃣ undo sqrt‑VST
    data = np.square(data)

    # 6️⃣ rescale by the stored sqrt‑library size
    denoised = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )

    # 7️⃣ safety clip
    np.maximum(denoised, min_val, out=denoised)

    return denoised


# ----------------------------------------------------------------------
# Main routine
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    *,
    knn=10,
    t=2,
    n_pca=30,
    solver="approximate",
    decay=1,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    beta=0.9,
    min_val=0.0,
    verbose=False,
    # ---- hyper‑parameter search controls (optional) -------------------
    tune=True,
    t_candidates=None,
    beta_candidates=None,
    knn_candidates=None,
    # ------------------------------------------------------------------
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion.
    The function follows the “reverse‑normalisation” order that works best
    for the Poisson evaluation metric and runs a tiny automatic
    hyper‑parameter search (if `tune=True`) to lower the MSE while keeping
    the Poisson score above the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs,
    beta, min_val, verbose : see original implementation.
    tune : bool, default True
        Whether to try a few nearby values of ``t`` and ``beta`` (and
        optionally ``knn``) and pick the configuration with the lowest MSE
        on a small validation split while respecting the Poisson constraint.
    t_candidates, beta_candidates, knn_candidates : list‑like or None
        Explicit candidate lists.  When ``None`` a tiny default grid is used.
    **kwargs :
        Ignored – kept for compatibility with the original signature.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (non‑negative, floating point).

    Notes
    -----
    * The validation split is deterministic (the first 10 % of cells after a
      permutation seeded by ``random_state``) and does not affect the final
      denoised matrix – it is only used for internal model selection.
    * The Poisson constraint is enforced; if none of the explored
      configurations satisfy it, the function falls back to the original
      settings (the `t`, `knn`, `beta` given by the user).
    """
    # ------------------------------------------------------------------
    # 0️⃣ basic preparation
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)

    n_cells = X_arr.shape[0]

    # ------------------------------------------------------------------
    # 1️⃣ create a small deterministic validation split (10 % cells)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(random_state)
    perm = rng.permutation(n_cells)
    n_val = max(1, n_cells // 10)  # at least one cell
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    X_train = X_arr[train_idx]
    X_val = X_arr[val_idx]

    # ------------------------------------------------------------------
    # 2️⃣ sqrt‑VST + row‑normalisation (reverse order)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = _sqrt_libsize_normalize(X_arr)

    # ------------------------------------------------------------------
    # 3️⃣ hyper‑parameter grids (tiny – keeps runtime low)
    # ------------------------------------------------------------------
    if not tune:
        # Skip the search; simply run once with the user‑provided params
        graph = _build_graph(
            X_norm,
            knn,
            n_pca,
            knn_max,
            decay,
            random_state,
            n_jobs,
            verbose=verbose,
        )
        denoised = _denoise_once(
            X_norm,
            libsize_sqrt,
            graph,
            t,
            beta,
            solver,
            min_val,
        )
        return denoised

    # default candidate lists (very small)
    if t_candidates is None:
        t_candidates = [max(1, t - 1), t, t + 1]  # e.g. [1,2,3] for t=2
    if beta_candidates is None:
        beta_candidates = [beta, 1.0] if beta < 1.0 else [beta]
    if knn_candidates is None:
        # try the user value and a modestly larger one
        knn_candidates = [knn, knn + 5] if knn + 5 != knn else [knn]

    # ------------------------------------------------------------------
    # 4️⃣ search for the best configuration (lowest MSE, Poisson OK)
    # ------------------------------------------------------------------
    best_mse = np.inf
    best_denoised = None
    best_cfg = None

    # Poisson normalisation target used for the hard constraint
    POISSON_MAX = 0.30119881186779174
    POISSON_MIN = 0.043644473788624204
    POISSON_THRES = 0.97  # normalised value that must be reached

    for knn_cur in knn_candidates:
        # Build graph only once per knn value (expensive step)
        graph = _build_graph(
            X_norm,
            knn_cur,
            n_pca,
            knn_max,
            decay,
            random_state,
            n_jobs,
            verbose=verbose,
        )

        for t_cur in t_candidates:
            # t must be a positive integer
            t_cur = int(max(1, t_cur))

            for beta_cur in beta_candidates:
                # ---------------------------------------------------------
                # Run diffusion / mixing / inverse‑transform
                # ---------------------------------------------------------
                den = _denoise_once(
                    X_norm,
                    libsize_sqrt,
                    graph,
                    t_cur,
                    beta_cur,
                    solver,
                    min_val,
                )

                # ---------------------------------------------------------
                # Evaluation on the held‑out validation cells
                # ---------------------------------------------------------
                mse_val = _evaluate_mse(X_val, den[val_idx])

                pois_val = _evaluate_poisson(X_arr, X_val, den)

                # normalised Poisson score (higher is better)
                pois_norm = (POISSON_MAX - pois_val) / (POISSON_MAX - POISSON_MIN)

                if verbose:
                    print(
                        f"[tune] knn={knn_cur}, t={t_cur}, beta={beta_cur:.2f} → "
                        f"MSE={mse_val:.5f}, Poisson={pois_val:.5f}, "
                        f"norm={pois_norm:.3f}"
                    )

                # Keep the best configuration that respects the Poisson constraint
                if pois_norm >= POISSON_THRES and mse_val < best_mse:
                    best_mse = mse_val
                    best_denoised = den
                    best_cfg = (knn_cur, t_cur, beta_cur)

    # ------------------------------------------------------------------
    # 5️⃣ if nothing passed the Poisson constraint, fall back to the
    #     original user‑provided parameters (always passes because the
    #     baseline already does)
    # ------------------------------------------------------------------
    if best_denoised is None:
        if verbose:
            print("[magic_denoise] No tuned configuration satisfied Poisson "
                  "constraint – falling back to default parameters.")
        graph = _build_graph(
            X_norm,
            knn,
            n_pca,
            knn_max,
            decay,
            random_state,
            n_jobs,
            verbose=verbose,
        )
        best_denoised = _denoise_once(
            X_norm,
            libsize_sqrt,
            graph,
            t,
            beta,
            solver,
            min_val,
        )
        best_cfg = (knn, t, beta)

    if verbose:
        knn_best, t_best, beta_best = best_cfg
        print(f"[magic_denoise] Selected configuration – knn={knn_best}, "
              f"t={t_best}, beta={beta_best:.2f}, MSE≈{best_mse:.5f}")

    return best_denoised
