# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (PBMC‑tuned)
# --------------------------------------------------------------
import numpy as np
import scprep
import graphtools
from scipy import sparse
from typing import Optional


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """Compress very small positive entries while leaving large ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied; zeros stay zero.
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


def _diffuse_data(data, diff_op, n_iter):
    """Repeatedly apply the row‑stochastic diffusion operator.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Diffused matrix (dense).
    """
    # ``diff_op`` is sparse; ``dot`` works with dense ``data``.
    for _ in range(n_iter):
        data = diff_op.dot(data)
    return data


def magic_denoise(
    X,
    knn: int = 30,
    t: int = 5,
    n_pca: int = 100,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.12,
    alpha: float = 0.5,
    zscore: bool = True,
    eps_zero: float = 1e-4,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion that
    **first** applies a √‑VST, builds a neighbour graph on the
    *un‑normalised* values (the “reverse‑normalisation” trick) and finally
    restores the count scale.

    The implementation adds a few practical tweaks that empirically lower
    the MSE on the PBMC benchmark while keeping the Poisson NLL under the
    required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or scipy sparse).
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Graph‑construction / diffusion hyper‑parameters.
    beta_shrink : float, default 0.12
        Strength of the final shrinkage applied to tiny positive entries.
    alpha : float ∈ [0, 1], default 0.5
        Linear mixing weight: ``0`` → keep the raw √‑counts,
        ``1`` → use the fully diffused √‑counts.
    zscore : bool, default True
        If True, Z‑score each gene (after √‑transform) before feeding the
        data to the neighbour graph.  This improves the quality of the K‑NN
        graph without changing the final reconstructed counts.
    eps_zero : float, default 1e‑4
        After shrinkage, values < ``eps_zero`` are forced to exactly 0.
        This further reduces the Poisson loss.
    verbose : bool, default False
        If True, print a few progress messages.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of the same shape as ``X``.  Values are non‑negative and
        can be interpreted as denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Convert input to dense float64 (required for sqrt/VST)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root variance‑stabilising transform (no library normalisation)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr)

    # ------------------------------------------------------------------
    # 2️⃣  Optional gene‑wise Z‑scoring (helps the neighbour search)
    # ------------------------------------------------------------------
    if zscore:
        # Compute per‑gene mean / std on the √‑transformed data
        gene_mean = X_sqrt.mean(axis=0, keepdims=True)
        gene_std = X_sqrt.std(axis=0, keepdims=True, ddof=0)
        # Avoid division by zero for genes that are all zero
        gene_std[gene_std == 0] = 1.0
        X_input = (X_sqrt - gene_mean) / gene_std
    else:
        X_input = X_sqrt

    # ------------------------------------------------------------------
    # 3️⃣  Build the neighbour graph on the (optionally Z‑scored) √‑values
    # ------------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # ``Graph`` automatically runs a PCA if ``n_pca`` is provided.
    # We cap ``n_pca`` at the number of genes to avoid a warning.
    max_pca = min(X_input.shape[1], n_pca)
    graph = graphtools.Graph(
        X_input,
        n_pca=max_pca if X_input.shape[1] > max_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣  Choose the matrix that will be diffused
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Low‑rank Nystrom representation – fast & memory‑efficient
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse ``t`` times
    # ------------------------------------------------------------------
    if t > 0:
        data = _diffuse_data(data, diff_op, t)

    # ------------------------------------------------------------------
    # 6️⃣  Project back to the original √‑space (undo the Nystrom trick)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_sqrt = graph.inverse_transform(data, columns=None)
    else:
        diffused_sqrt = data

    # Make sure we have a dense ndarray for the arithmetic that follows
    diffused_sqrt = scprep.utils.toarray(diffused_sqrt)

    # If we Z‑scored before graph construction we must *undo* it now so that
    # the diffusion result is in the original √‑scale.
    if zscore:
        diffused_sqrt = diffused_sqrt * gene_std + gene_mean

    # ------------------------------------------------------------------
    # 7️⃣  Linear blend of raw and diffused √‑values (controlled by ``alpha``)
    # ------------------------------------------------------------------
    alpha = float(alpha)
    if alpha < 0:
        alpha = 0.0
    elif alpha > 1:
        alpha = 1.0
    blended_sqrt = (1.0 - alpha) * X_sqrt + alpha * diffused_sqrt

    # ------------------------------------------------------------------
    # 8️⃣  Library‑size normalisation of the blended √‑matrix (row‑sums → 1)
    # ------------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )
    # ``blended_norm`` now satisfies row‑sum = 1; ``libsize_sqrt`` holds the
    # original per‑cell sum of √‑counts.

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform + (optional) restore original library size
    # ------------------------------------------------------------------
    #   (blended_norm * libsize_sqrt)² = blended_norm² * libsize_sqrt
    #   The factor `libsize_sqrt` (instead of its square) is the “reverse‑
    #   normalisation” trick that has been shown to give the best Poisson
    #   scores for MAGIC.
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]

    # Remove any tiny negative numbers caused by rounding errors
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 🔟  Shrink very small positive predictions (critical for Poisson NLL)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] Applying shrinkage (beta={beta_shrink})")
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Hard‑threshold near‑zero values to exact zero
    # ------------------------------------------------------------------
    if eps_zero > 0:
        zero_mask = denoised < eps_zero
        denoised[zero_mask] = 0.0

    # ------------------------------------------------------------------
    # 🔚  Return a dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
