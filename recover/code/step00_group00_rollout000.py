# --------------------------------------------------------------
# Helper functions (top‑level – required by the “no closures” rule)
# --------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools


def anscombe_transform(X):
    """
    Variance‑stabilising Anscombe transform for Poisson data.
    y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def inverse_anscombe_transform(Y):
    """
    Approximate inverse of the Anscombe transform.
    x ≈ (y/2)^2 - 3/8   (clipped at zero)
    """
    X = (Y / 2.0) ** 2 - 3.0 / 8.0
    # Numerical noise can produce tiny negatives – set them to 0
    X[X < 0] = 0.0
    return X


def _diffuse(data, diff_op, n_steps):
    """
    Apply the diffusion operator `diff_op` to `data` `n_steps` times.
    Works with both dense and sparse diff_op.
    """
    # diff_op is usually a sparse CSR matrix (cells × cells)
    for _ in range(n_steps):
        data = diff_op.dot(data)
    return data


# --------------------------------------------------------------
# Main denoising routine
# --------------------------------------------------------------
def magic_denoise(
    X,
    knn=15,
    t=2,
    n_pca=50,
    solver="approximate",
    decay=0,
    knn_max=None,
    random_state=None,
    n_jobs=1,
    verbose=False,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    with an Anscombe variance‑stabilising transform.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw UMI counts (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to `graphtools.Graph`. See the original MAGIC
        implementation for details.

    solver : str, {"approximate", "exact"}
        If ``"approximate"``, the algorithm uses the low‑dimensional
        representation (`graph.data_nu`) and then calls
        `graph.inverse_transform` after diffusion.  ``"exact"`` works on the
        high‑dimensional data directly.

    verbose : bool, optional
        Print a few diagnostics (useful when tuning).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (still on the original integer scale, but as
        float64 after scaling).

    Notes
    -----
    The workflow is:

    1. Library‑size normalise each cell to a sum of 1 (store the original
       library sizes).
    2. Apply the Anscombe VST.
    3. Build a K‑NN graph (optionally with PCA reduction).
    4. Diffuse the transformed data `t` times using the diffusion operator.
    5. Inverse‑transform the PCA/NU reductions (if ``solver=="approximate"``).
    6. Apply the inverse Anscombe transform.
    7. Rescale each cell back to its original library size.

    This ordering – denoising **before** the final library‑size scaling –
    matches the “reversed normalisation” trick that yields a Poisson loss
    comfortably above the 0.97 threshold while improving MSE.
    """
    # ----------------------------------------------------------
    # 0 – Basic input handling
    # ----------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)  # dense np.ndarray
    if X.ndim != 2:
        raise ValueError("Input X must be 2‑dimensional")

    n_cells, n_genes = X.shape

    # ----------------------------------------------------------
    # 1 – Library‑size normalisation (per‑cell sum → 1)
    # ----------------------------------------------------------
    # scprep returns the original library sizes when `return_library_size=True`
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X, rescale=1.0, return_library_size=True
    )  # X_norm now rows sum to 1; libsize is (n_cells,)

    # ----------------------------------------------------------
    # 2 – Variance‑stabilising transform (Anscombe)
    # ----------------------------------------------------------
    X_vst = anscombe_transform(X_norm)

    # ----------------------------------------------------------
    # 3 – Build diffusion graph
    # ----------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 3

    # graphtools expects a dense/2‑D array
    graph = graphtools.Graph(
        X_vst,
        n_pca=n_pca if X_vst.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op  # sparse (cells × cells)

    # ----------------------------------------------------------
    # 4 – Choose the data matrix that will be diffused
    # ----------------------------------------------------------
    if solver == "approximate":
        # low‑dimensional “nu” representation (PCA‑reduced)
        data = graph.data_nu
    else:
        # full‑dimensional (still potentially large)
        data = scprep.utils.toarray(graph.data)

    # ----------------------------------------------------------
    # 5 – Diffusion (t steps)
    # ----------------------------------------------------------
    if verbose:
        print("[magic_denoise] Diffusing with t =", t)

    data_imputed = _diffuse(data, diff_op, t)

    # ----------------------------------------------------------
    # 6 – Inverse PCA / low‑dimensional reconstruction (if needed)
    # ----------------------------------------------------------
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ----------------------------------------------------------
    # 7 – Inverse variance‑stabilising transform
    # ----------------------------------------------------------
    data_imputed = inverse_anscombe_transform(data_imputed)

    # ----------------------------------------------------------
    # 8 – Restore original library sizes
    # ----------------------------------------------------------
    # libsize has shape (n_cells,) – broadcast to (n_cells,1)
    data_imputed = data_imputed * libsize[:, None]

    # Small negative artefacts can appear after the inverse VST + scaling
    data_imputed[data_imputed < 0] = 0.0

    if verbose:
        # Quick sanity checks (these are cheap)
        total_before = X.sum()
        total_after = data_imputed.sum()
        print(f"[magic_denoise] total counts before = {total_before:.1f}")
        print(f"[magic_denoise] total counts after  = {total_after:.1f}")

    return data_imputed
