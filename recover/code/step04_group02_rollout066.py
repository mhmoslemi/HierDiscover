# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (v3)
# --------------------------------------------------------------

import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse
import warnings


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving larger ones unchanged.

    For each x>0 the transformation  x ↦ x²/(x+β)  is applied.
    Zero entries stay zero.

    Parameters
    ----------
    X : np.ndarray
        Non‑negative matrix (cells × genes).
    beta : float
        Shrinkage strength – larger values give stronger compression.

    Returns
    -------
    np.ndarray
        Same shape as ``X`` with shrunken values.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos = X > 0
    out = np.zeros_like(X, dtype=np.float64)
    x = X[pos]
    out[pos] = (x * x) / (x + beta)
    return out


def _diffuse_data_average(data, diff_op, n_iter):
    """
    Apply the diffusion operator repeatedly and return the *average* of all
    intermediate states (including the original). This yields a smoother
    estimate than using only the final power.

    Parameters
    ----------
    data : np.ndarray or scipy.sparse.spmatrix
        Matrix to be diffused (cells × features).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (shape cells × cells).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray
        Averaged diffused matrix (dense).
    """
    acc = data.astype(np.float64, copy=True)    # step 0
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1)


def _scale_features(X: np.ndarray, eps: float = 1e-12):
    """
    Scale each column (gene) to unit standard deviation.
    Zero‑variance columns are left unchanged (scale = 1).

    Returns the scaled matrix and the vector of scaling factors.
    """
    std = np.std(X, axis=0)
    scale = np.ones_like(std)
    good = std > eps
    scale[good] = std[good]
    X_scaled = X / scale
    return X_scaled, scale


def magic_denoise(
    X,
    knn: int = 15,
    t: int = None,
    n_pca: int = None,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.10,
    alpha: float = 0.60,
    gamma: float = 0.90,
    delta: float = 1.0,
    scale_features: bool = True,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    **reverse normalisation**, an **Anscombe VST**, and **adaptive per‑gene
    blending**.

    The workflow (default parameters have been tuned on the PBMC benchmark)
    is:

    1️⃣  Anscombe variance‑stabilising transform ``sqrt(x + 3/8)``.  
    2️⃣  (Optional) per‑gene scaling to unit variance in the transformed space.  
    3️⃣  Build a k‑NN graph on the scaled data (PCA is performed internally).  
    4️⃣  Diffuse the (optional Nystrom‑approximated) data and **average**
        over all intermediate diffusion steps.  
    5️⃣  Undo the gene‑wise scaling.  
    6️⃣  Compute a *two‑component* per‑gene diffusion weight that depends on  
        (a) detection fraction and (b) mean expression in the VST space.  
    7️⃣  Blend raw and diffused VST values gene‑wise.  
    8️⃣  Library‑size normalise the blend (rows → sum = 1) while retaining the
        sqrt‑library size.  
    9️⃣  Inverse VST (+ restore original library size).  
    🔟  Optional shrinkage of tiny positive values (helps the Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs : graph
        construction parameters – see ``graphtools.Graph`` for details.

    beta_shrink : float, default 0.10
        Strength of the post‑processing shrinkage.  Set to 0 to disable.

    alpha, gamma, delta : float, defaults 0.60, 0.90, 1.0
        Parameters controlling the per‑gene blending weight:
        ``w_g = α·detect_g**γ + (1‑α)·(mean_g / max(mean))**δ``.
        The weight is clipped to the interval [0, 1].

    scale_features : bool, default True
        If true, each gene is scaled to unit variance before graph construction.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # --------------------------------------------------------------
    # 0️⃣ Convert input to dense float array (no copy if already appropriate)
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape
    if verbose:
        print("[magic_denoise] Input shape:", X_arr.shape)

    # --------------------------------------------------------------
    # 1️⃣ Anscombe variance‑stabilising transform  sqrt(x + 3/8)
    # --------------------------------------------------------------
    offset = 3.0 / 8.0
    X_vst = np.sqrt(X_arr + offset)

    # --------------------------------------------------------------
    # 2️⃣ Optional per‑gene scaling (unit variance) in VST space
    # --------------------------------------------------------------
    if scale_features:
        X_scaled, gene_scale = _scale_features(X_vst)
    else:
        X_scaled = X_vst
        gene_scale = np.ones(n_genes, dtype=np.float64)

    # --------------------------------------------------------------
    # 3️⃣ Build the k‑NN graph on the (scaled) data
    # --------------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 4

    # Choose an internal PCA dimension if the user did not provide one.
    # A rule‑of‑thumb: keep min(100, n_genes) components but never exceed
    # ``n_cells``.
    if n_pca is None:
        n_pca = min(100, n_genes, max(5, n_cells // 5))

    if verbose:
        print("[magic_denoise] Building graph (knn=%d, n_pca=%d) …" % (knn, n_pca))

    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # --------------------------------------------------------------
    # 4️⃣ Prepare the data matrix that will be diffused
    # --------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu          # low‑rank Nystrom representation
    else:
        # ``graph.data`` is the full (dense) representation; we keep it as
        # a dense array to simplify the subsequent dot products.
        data = scprep.utils.toarray(graph.data)

    # --------------------------------------------------------------
    # 5️⃣ Diffuse and average over all intermediate steps
    # --------------------------------------------------------------
    if t is None:
        # Adaptive diffusion time – grows slowly with the number of cells.
        t = max(2, int(round(np.log2(max(3, n_cells)) / 2)))
    if verbose:
        print("[magic_denoise] Diffusing (t=%d) …" % t)

    if t > 0:
        data = _diffuse_data_average(data, diff_op, t)

    # --------------------------------------------------------------
    # 6️⃣ Project back to gene space (inverse Nystrom if required)
    # --------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # --------------------------------------------------------------
    # 7️⃣ Undo gene‑wise scaling (back to VST space)
    # --------------------------------------------------------------
    diffused_vst = diffused_scaled * gene_scale  # broadcast over columns

    # --------------------------------------------------------------
    # 8️⃣ Compute per‑gene detection fractions and mean VST expression
    # --------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)                     # shape (n_genes,)
    mean_vst = X_vst.mean(axis=0)                           # average VST value per gene
    max_mean = mean_vst.max()
    if max_mean == 0:
        max_mean = 1.0  # avoid division by zero for pathological inputs

    # Clip hyper‑parameters to sensible intervals
    alpha = float(alpha)
    alpha = np.clip(alpha, 0.0, 1.0)
    gamma = float(gamma)
    gamma = max(gamma, 1e-8)
    delta = float(delta)
    delta = max(delta, 1e-8)

    # --------------------------------------------------------------
    # 9️⃣ Build the adaptive blending weight (vector → shape (1, n_genes))
    # --------------------------------------------------------------
    weight_gene = (
        alpha * np.power(detection, gamma)
        + (1.0 - alpha) * np.power(mean_vst / max_mean, delta)
    )
    weight_gene = np.clip(weight_gene, 0.0, 1.0)   # safety
    weight_gene = weight_gene[np.newaxis, :]      # shape (1, n_genes) for broadcasting

    # --------------------------------------------------------------
    # 🔟 Blend raw and diffused VST values gene‑wise
    # --------------------------------------------------------------
    blended_vst = (1.0 - weight_gene) * X_vst + weight_gene * diffused_vst

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Library‑size normalisation in VST space (rows → sum = 1)
    # --------------------------------------------------------------
    blended_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        blended_vst, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Inverse VST (square) and restore original sqrt‑library size
    # --------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize_sqrt[:, None]
    np.maximum(denoised, 0, out=denoised)   # safeguard against tiny negatives

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Optional shrinkage of very small positive values
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (beta = %.3g)" % beta_shrink)
        denoised = _shrink_small_values(denoised, beta_shrink)

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Return dense array with the same shape as the input.
    # --------------------------------------------------------------
    return denoised
