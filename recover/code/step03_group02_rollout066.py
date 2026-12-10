# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied; zeros stay zero.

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


def _diffuse_data(data, diff_op, n_iter):
    """
    Repeatedly apply the row‑stochastic diffusion operator.

    Parameters
    ----------
    data : np.ndarray (cells × features)
        Matrix to be diffused.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
    n_iter : int
        Number of diffusion steps (power of the operator).

    Returns
    -------
    np.ndarray
        Diffused matrix (dense).
    """
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    knn: int = 20,
    t: int = 4,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.07,
    alpha: float = 0.5,
    transform: str = "sqrt",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    **first** applies a variance‑stabilising transform (VST), builds a neighbour
    graph on the *un‑normalised* VST values (the “reverse‑normalisation” trick),
    performs exact diffusion on the full VST matrix, and finally restores a
    scaled count representation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.  The defaults
        (knn=20, t=4, n_pca=30) are tuned for the PBMC benchmark.

    beta_shrink : float, default 0.07
        Strength of the final shrinkage applied to tiny positive entries.
        Values >0 push very small predictions toward zero – essential for a low
        Poisson NLL.

    alpha : float, default 0.5
        Linear mixing weight between the raw VST matrix and the diffused
        VST matrix (0 → pure raw, 1 → pure diffused).

    transform : {\"sqrt\", \"anscombe\"}, default \"sqrt\"
        Choice of variance‑stabilising transform.  ``sqrt`` is the classic
        MAGIC choice; ``anscombe`` uses the Anscombe VST (2·√(x+3/8)).

    verbose : bool, default False
        If True, prints a few progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert to a dense ``float64`` array (required for diffusion)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] input shape:", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (no library‑size normalisation)
    # ------------------------------------------------------------------
    if transform == "sqrt":
        V = np.sqrt(X_arr)
    elif transform == "anscombe":
        # 2·√(x + 3/8)  –  the classic Anscombe VST for Poisson data
        V = 2.0 * np.sqrt(X_arr + 3.0 / 8.0)
    else:
        raise ValueError(f"Unsupported transform '{transform}'. "
                         "Choose 'sqrt' or 'anscombe'.")

    # ------------------------------------------------------------------
    # 2️⃣  Build the neighbour graph on the VST matrix (reverse‑norm trick)
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    if verbose:
        print("[magic_denoise] building graph (knn=%d, n_pca=%d)" % (knn, n_pca))

    graph = graphtools.Graph(
        V,
        n_pca=n_pca if V.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 3️⃣  Exact diffusion of the **full** VST matrix
    # ------------------------------------------------------------------
    if t > 0:
        V_diffused = _diffuse_data(V, diff_op, t)
    else:
        V_diffused = V

    # ------------------------------------------------------------------
    # 4️⃣  Linear blend of raw and diffused VST matrices
    # ------------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    elif alpha > 1.0:
        alpha = 1.0
    V_blended = (1.0 - alpha) * V + alpha * V_diffused

    # ------------------------------------------------------------------
    # 5️⃣  Reverse‑normalisation: divide by the row‑sum of the blended VST
    # ------------------------------------------------------------------
    row_sum = np.sum(V_blended, axis=1, keepdims=True)
    # Guard against division by zero (should not happen for real data)
    eps = 1e-12
    row_sum = np.where(row_sum == 0, eps, row_sum)

    # ------------------------------------------------------------------
    # 6️⃣  Inverse VST (sqrt → square  /  Anscombe → ((y/2)² – 3/8))
    # ------------------------------------------------------------------
    if transform == "sqrt":
        inv = np.square(V_blended)          # √‑counts  →  counts (unnormalised)
    else:  # anscombe
        inv = (V_blended / 2.0) ** 2 - 3.0 / 8.0
        inv = np.maximum(inv, 0.0)          # clip negative artefacts

    # ------------------------------------------------------------------
    # 7️⃣  Apply the reverse‑normalisation scaling (counts / row‑sum(V))
    # ------------------------------------------------------------------
    denoised = inv / row_sum

    # ------------------------------------------------------------------
    # 8️⃣  Optional shrinkage of very small positive entries – crucial for Poisson NLL
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print(f"[magic_denoise] applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 9️⃣  Final sanity check – no negative numbers
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    return denoised
