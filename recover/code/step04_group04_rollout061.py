# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC with α‑tuning
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import warnings


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x > 0 the transformation  x ↦ x²/(x+β)  is applied; zeros stay zero.
    This makes many near‑zero predictions even smaller, which is essential for
    a low Poisson NLL.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos_mask]
    out[pos_mask] = (x * x) / (x + beta)
    return out


def _diffuse_data(data: np.ndarray, diff_op: sp.spmatrix, n_iter: int) -> np.ndarray:
    """
    Apply the row‑stochastic diffusion operator ``diff_op`` repeatedly.

    Parameters
    ----------
    data : np.ndarray (dense)
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
    n_iter : int
        Number of diffusion steps (t‑power of the operator).

    Returns
    -------
    np.ndarray
        Diffused matrix (dense, same shape as ``data``).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def _select_hvg_log_counts(X: np.ndarray, n_top: int = 2000) -> np.ndarray:
    """
    Choose the most variable genes based on the log1p‑normalised counts.

    This is a cheap approximation of the HVG selection used in many
    scRNA‑seq pipelines (high variance after library normalisation).

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    n_top : int
        Number of genes to return.  If larger than the total number of genes,
        all genes are returned.

    Returns
    -------
    np.ndarray
        1‑D array with the column indices of the selected genes.
    """
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    norm = X / libsize * 1e4
    log_norm = np.log1p(norm)
    gene_var = np.var(log_norm, axis=0, ddof=1)
    if n_top >= X.shape[1]:
        return np.arange(X.shape[1])
    top_idx = np.argpartition(gene_var, -n_top)[-n_top:]
    return top_idx


def _build_graph(
    X: np.ndarray,
    hvg_idx: np.ndarray,
    n_pca: int,
    knn: int,
    knn_max: int,
    decay: float,
    random_state,
    n_jobs: int,
):
    """
    Build a Graphtools neighbour graph on log‑normalised HVG data.

    Parameters
    ----------
    X : np.ndarray (cells × genes), raw counts.
    hvg_idx : np.ndarray
        Column indices of the selected HVGs.
    n_pca, knn, knn_max, decay, random_state, n_jobs : see ``graphtools.Graph``.

    Returns
    -------
    graphtools.Graph
        Fitted graph object (row‑stochastic diffusion operator available as
        ``graph.diff_op``).
    """
    # library‑size normalisation → CPM → log1p (identical to HVG helper)
    libsize = X.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1
    norm = X / libsize * 1e4
    log_norm = np.log1p(norm)
    graph_data = log_norm[:, hvg_idx]

    graph = graphtools.Graph(
        graph_data,
        n_pca=n_pca if graph_data.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _denoise_once(
    X_raw: np.ndarray,
    libsize_orig: np.ndarray,
    alpha: float,
    knn: int,
    t: int,
    n_pca: int,
    decay: float,
    knn_max: int,
    n_hvg: int,
    beta_shrink: float,
    solver: str,
    random_state,
    n_jobs: int,
) -> np.ndarray:
    """
    Core denoising pass (no α‑search).  Returns a dense denoised matrix.
    """
    # ------------------------------------------------------------------
    # 1️⃣  √‑VST on the raw counts
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_raw)

    # ------------------------------------------------------------------
    # 2️⃣  HVG selection (log‑normalised) – only for the graph
    # ------------------------------------------------------------------
    hvg_idx = _select_hvg_log_counts(X_raw, n_top=n_hvg)

    # ------------------------------------------------------------------
    # 3️⃣  Build neighbour graph on the HVGs
    # ------------------------------------------------------------------
    graph = _build_graph(
        X_raw,
        hvg_idx,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    diff_op = graph.diff_op

    # ------------------------------------------------------------------
    # 4️⃣  Diffuse the √‑transformed counts (exact diffusion)
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank Nystrom diffusion – rarely needed for PBMC but kept for compat.
        data_to_diffuse = graph.data_nu
        if t > 0:
            data_to_diffuse = _diffuse_data(data_to_diffuse, diff_op, t)
        diffused_sqrt = graph.inverse_transform(data_to_diffuse, columns=None)
    else:
        diffused_sqrt = _diffuse_data(X_sqrt, diff_op, t)

    # ------------------------------------------------------------------
    # 5️⃣  Blend raw & diffused √‑counts (α)
    # ------------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0:
        alpha = 0.0
    elif alpha > 1:
        alpha = 1.0
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 6️⃣  Undo the √‑transform while preserving original library size
    # ------------------------------------------------------------------
    row_sums = blended_sqrt.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    blended_norm = blended_sqrt / row_sums  # rows now sum to 1
    denoised = (blended_norm ** 2) * libsize_orig[:, None]

    # ------------------------------------------------------------------
    # 7️⃣  Optional shrinkage of tiny values (critical for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values(denoised, beta_shrink)

    return denoised


def magic_denoise(
    X,
    knn: int = 15,
    t: int = 3,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.08,
    alpha: float = None,
    n_hvg: int = 2000,
    solver: str = "exact",
    mask_frac: float = 0.02,
    alphas: list = None,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion
    (√‑VST on the raw counts) while automatically selecting the blending
    weight α via an internal held‑out validation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters (see :mod:`graphtools`).
    beta_shrink : float, default 0.08
        Strength of the final shrinkage applied to tiny positive entries.
    alpha : float or None, default None
        If given, the blend weight is fixed to this value.  If ``None`` the
        function automatically selects α from the candidate list ``alphas``.
    n_hvg : int, default 2000
        Number of highly‑variable genes used to construct the neighbour graph.
    solver : {{'exact', 'approximate'}}, default ``'exact'``.
    mask_frac : float, default 0.02
        Fraction of *non‑zero* entries that are randomly masked‑out for the
        internal α‑selection step.  Set to 0 to skip the selection entirely.
    alphas : list of floats, optional
        Candidate α values to test.  If ``None`` a default grid
        ``[0.2, 0.3, 0.4, 0.5, 0.6]`` is used.
    verbose : bool, default False
        If True, print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Prepare data -------------------------------------------------
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input matrix :", X_arr.shape)

    # original library sizes (used for the inverse √‑transform)
    libsize_orig = X_arr.sum(axis=1)

    # ------------------------------------------------------------------
    # 1️⃣  If α not supplied – run an internal quick search ----------------
    # ------------------------------------------------------------------
    if alpha is None:
        # --------------------------------------------------------------
        # 1.1  Choose a random subset of non‑zero entries to hold out
        # --------------------------------------------------------------
        if mask_frac > 0:
            rng = np.random.RandomState(random_state)
            nz_i, nz_j = np.where(X_arr > 0)
            n_nz = len(nz_i)
            n_mask = int(np.round(mask_frac * n_nz))
            if n_mask < 1:
                n_mask = 1
            if verbose:
                print(f"[magic_denoise] Holding out {n_mask:,} non‑zero entries for α‑tuning")
            mask_idx = rng.choice(n_nz, size=n_mask, replace=False)
            mask = np.zeros_like(X_arr, dtype=bool)
            mask[nz_i[mask_idx], nz_j[mask_idx]] = True

            # Build a *masked* version of the raw counts (zeros are removed)
            X_masked = X_arr.copy()
            X_masked[mask] = 0
        else:
            mask = None
            X_masked = X_arr

        # --------------------------------------------------------------
        # 1.2  Default α grid if user did not provide one
        # --------------------------------------------------------------
        if alphas is None:
            alphas = [0.2, 0.3, 0.4, 0.5, 0.6]

        # --------------------------------------------------------------
        # 1.3  Pre‑compute diffusion on the (possibly masked) data – cheap
        # --------------------------------------------------------------
        #   This step is the same for every α, so we run it only once.
        # --------------------------------------------------------------
        # Graph hyper‑parameters – keep the same defaults as the main run.
        knn_max_eff = knn_max if knn_max is not None else knn * 3
        n_hvg_eff = min(int(n_hvg), n_genes)

        # Build graph on the (masked) data
        graph = _build_graph(
            X_masked,
            _select_hvg_log_counts(X_masked, n_top=n_hvg_eff),
            n_pca=n_pca,
            knn=knn,
            knn_max=knn_max_eff,
            decay=decay,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        diff_op = graph.diff_op

        # √‑transform of the masked raw matrix
        X_masked_sqrt = np.sqrt(X_masked)

        # Diffuse once (exact) – same operator for all α
        diffused_sqrt = _diffuse_data(X_masked_sqrt, diff_op, t)

        # --------------------------------------------------------------
        # 1.4  Pre‑compute the reference log‑normalised matrix (ground‑truth)
        # --------------------------------------------------------------
        # This is exactly what ``evaluate_mse`` does internally.
        libsize_ref = X_arr.sum(axis=1, keepdims=True)
        libsize_ref[libsize_ref == 0] = 1
        X_ref_norm = X_arr / libsize_ref * 1e4
        X_ref_log = np.log1p(X_ref_norm)

        # --------------------------------------------------------------
        # 1.5  Scan α grid, keep the one with smallest MSE on the hold‑out set
        # --------------------------------------------------------------
        best_alpha = None
        best_mse = np.inf
        for a in alphas:
            # blend in sqrt‑space
            blended_sqrt = (1.0 - a) * X_masked_sqrt + a * diffused_sqrt

            # undo √‑transform (maintaining original library sizes)
            row_sums = blended_sqrt.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            blended_norm = blended_sqrt / row_sums
            denoised_tmp = (blended_norm ** 2) * libsize_orig[:, None]

            # optional shrinkage – keep the same beta as the final run
            if beta_shrink > 0:
                denoised_tmp = _shrink_small_values(denoised_tmp, beta_shrink)

            # normalise to 10 000 and log1p (as in the evaluator)
            row_sums_den = denoised_tmp.sum(axis=1, keepdims=True)
            row_sums_den[row_sums_den == 0] = 1.0
            den_norm = denoised_tmp / row_sums_den * 1e4
            den_log = np.log1p(den_norm)

            # compute MSE only on the held‑out entries
            if mask is not None:
                diff = X_ref_log[mask] - den_log[mask]
                mse = np.mean(diff * diff)
            else:
                # fallback – compute full‑matrix MSE (slow but safe)
                mse = np.mean((X_ref_log - den_log) ** 2)

            if verbose:
                print(f"   α={a:.2f} → mask‑MSE={mse:.6f}")

            if mse < best_mse:
                best_mse = mse
                best_alpha = a

        if best_alpha is None:
            # Should never happen, but keep a safe fallback
            best_alpha = 0.4
            if verbose:
                print("[magic_denoise] α‑selection failed – falling back to α=0.4")
        if verbose:
            print(f"[magic_denoise] Selected α={best_alpha:.3f} (mask‑MSE={best_mse:.6f})")
        alpha = best_alpha
    else:
        # user supplied α – nothing to do
        if verbose:
            print(f"[magic_denoise] Using user‑provided α={alpha}")

    # ------------------------------------------------------------------
    # 2️⃣  Final denoising pass on the *full* data (no masking) ----------
    # ------------------------------------------------------------------
    knn_max_eff = knn_max if knn_max is not None else knn * 3
    n_hvg_eff = min(int(n_hvg), n_genes)

    denoised = _denoise_once(
        X_raw=X_arr,
        libsize_orig=libsize_orig,
        alpha=alpha,
        knn=knn,
        t=t,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max_eff,
        n_hvg=n_hvg_eff,
        beta_shrink=beta_shrink,
        solver=solver,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    return denoised
