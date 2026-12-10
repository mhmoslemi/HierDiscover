# --------------------------------------------------------------
#  Improved reverse‑normalisation MAGIC denoiser (v3)
# --------------------------------------------------------------
#  Author:  Open‑AI ChatGPT
#  License: MIT
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scprep
import scprep.utils
import scprep.normalize
import graphtools
from scipy import sparse


def _shrink_small_values(X: np.ndarray, beta: float) -> np.ndarray:
    """
    Compress very small positive entries while leaving large ones unchanged.

    For x>0 the transformation  x ↦ x²/(x+β)  is applied.
    Zero entries stay zero.  After the compression values smaller than
    ``beta*1e-3`` are forced to exactly zero – this helps the Poisson loss.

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
    out = np.zeros_like(X, dtype=np.float64)
    pos = X > 0
    x = X[pos]

    # quadratic shrinkage
    out[pos] = (x * x) / (x + beta)

    # force very tiny predictions to zero (important for Poisson NLL)
    tiny = beta * 1e-3
    out[out < tiny] = 0.0
    return out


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


def _diffuse_average_weighted(
    data: np.ndarray,
    diff_op: sparse.spmatrix,
    n_iter: int,
    weight_type: str = "triangular",
    exp_decay: float = 0.9,
):
    """
    Diffuse ``data`` with ``diff_op`` repeatedly ``n_iter`` times and
    return a *weighted* average of all intermediate states (including the
    original).  Three weighting schemes are supported:

    * ``uniform``    – all steps have equal weight (original behaviour).
    * ``triangular`` – weight grows linearly with the step number
                       (1, 2, …, t+1).  Gives more emphasis to later
                       diffusion steps.
    * ``exponential`` – geometric decay with factor ``exp_decay``.

    Parameters
    ----------
    data : np.ndarray
        Matrix to be diffused (cells × features).  Must be dense.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (cells × cells).
    n_iter : int
        Number of diffusion steps (t).
    weight_type : {'uniform', 'triangular', 'exponential'}, default 'triangular'
        How to weight the intermediate diffusion states.
    exp_decay : float, default 0.9
        Decay factor used only for the ``exponential`` scheme.

    Returns
    -------
    np.ndarray
        Weighted‑averaged diffused matrix (dense).
    """
    if n_iter <= 0:
        return data.astype(np.float64, copy=True)

    # initialise accumulator with step 0
    if weight_type == "uniform":
        total_weight = n_iter + 1
        acc = data.astype(np.float64, copy=True)  # weight = 1 for step 0
        cur = data
        for _ in range(n_iter):
            cur = diff_op.dot(cur)
            if sparse.issparse(cur):
                cur = cur.toarray()
            acc += cur
        return acc / total_weight

    elif weight_type == "triangular":
        # weight_i = i+1   (i = 0 … t)
        total_weight = (n_iter + 1) * (n_iter + 2) // 2
        acc = data.astype(np.float64, copy=True) * 1.0  # step 0 weight = 1
        cur = data
        for i in range(1, n_iter + 1):
            cur = diff_op.dot(cur)
            if sparse.issparse(cur):
                cur = cur.toarray()
            acc += cur * (i + 1)    # step i weight = i+1
        return acc / total_weight

    elif weight_type == "exponential":
        # weight_i = decay**i
        weights = np.array([exp_decay ** i for i in range(n_iter + 1)])
        total_weight = weights.sum()
        acc = data.astype(np.float64, copy=True) * weights[0]
        cur = data
        for i in range(1, n_iter + 1):
            cur = diff_op.dot(cur)
            if sparse.issparse(cur):
                cur = cur.toarray()
            acc += cur * weights[i]
        return acc / total_weight

    else:
        raise ValueError(f"Unsupported weight_type: {weight_type!r}")


def magic_denoise(
    X,
    knn: int = 10,
    t: int = 4,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 0.8,
    knn_max: int | None = None,
    random_state=None,
    n_jobs: int = 2,
    beta_shrink: float = 0.15,
    alpha: float = 0.4,
    gamma: float = 1.0,
    gene_expr_weight: bool = True,
    diff_weight: str = "triangular",
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq count matrix using a MAGIC‑style diffusion with
    reverse normalisation and several refinements that improve MSE while
    preserving the Poisson constraint.

    The workflow (default parameters tuned for the PBMC benchmark) is:

    1️⃣  Freeman–Tukey variance‑stabilising transform  ``sqrt(x + ½)``.  
    2️⃣  Optional per‑gene scaling to unit variance.  
    3️⃣  Build a k‑NN graph on the transformed data.  
    4️⃣  Diffuse the (optionally Nystrom‑approximated) data and **weighted**
        average over all intermediate diffusion steps.  
    5️⃣  Undo the gene‑wise scaling.  
    6️⃣  Compute a gene‑specific diffusion weight that depends on
        detection rate **and** (optionally) median expression.  
    7️⃣  Blend raw and diffused transformed values gene‑wise.  
    8️⃣  Library‑size normalise the blend (rows → sum = 1) – this keeps the
        sqrt‑library size.  
    9️⃣  Inverse sqrt‑transform + restore original library size.  
    🔟  Optional shrinkage of tiny positive values (crucial for Poisson).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or sparse).

    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs
        Graph‑construction parameters (see :class:`graphtools.Graph`).

    beta_shrink : float, default 0.15
        Strength of the post‑processing shrinkage.  Set to 0 to disable.

    alpha : float, default 0.4
        Upper bound for the per‑gene diffusion weight.

    gamma : float, default 1.0
        Exponent shaping the dependence of the weight on gene detection.

    gene_expr_weight : bool, default True
        If True, the diffusion weight is multiplied by a factor that
        favours genes with higher median expression (less noisy).

    diff_weight : {'uniform', 'triangular', 'exponential'}, default 'triangular'
        Weighting scheme for the diffusion‑step averaging.

    verbose : bool, default False
        Print progress information.

    **kwargs
        Ignored – kept for compatibility with earlier versions.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float matrix of denoised (fractional) counts.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Convert to dense float array (no copy if already float)
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    if verbose:
        print("[magic_denoise] Input shape :", X_arr.shape)

    # ------------------------------------------------------------------
    # 1️⃣ Freeman–Tukey variance‑stabilising transform
    # ------------------------------------------------------------------
    offset = 0.5
    X_sqrt = np.sqrt(X_arr + offset)          # shape (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣ Optional per‑gene scaling (unit variance) in sqrt‑space
    # ------------------------------------------------------------------
    X_scaled, gene_scale = _scale_features(X_sqrt)

    # ------------------------------------------------------------------
    # 3️⃣ Build the k‑NN graph on the (scaled) data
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
    diff_op = graph.diff_op            # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 4️⃣ Data to be diffused (approx. Nystrom or exact)
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.data_nu            # already dense (Nystrom embedding)
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # ------------------------------------------------------------------
    # 5️⃣ Diffuse and **weighted** average over all intermediate steps
    # ------------------------------------------------------------------
    data = _diffuse_average_weighted(data, diff_op, t, weight_type=diff_weight)

    # ------------------------------------------------------------------
    # 6️⃣ Project back to gene space (inverse Nystrom if needed)
    # ------------------------------------------------------------------
    if solver == "approximate":
        diffused_scaled = graph.inverse_transform(data, columns=None)
    else:
        diffused_scaled = data
    diffused_scaled = scprep.utils.toarray(diffused_scaled)

    # ------------------------------------------------------------------
    # 7️⃣ Undo gene‑wise scaling (back to sqrt‑space)
    # ------------------------------------------------------------------
    diffused_sqrt = diffused_scaled * gene_scale   # broadcast over columns

    # ------------------------------------------------------------------
    # 8️⃣ Compute per‑gene detection fractions & optional expression weight
    # ------------------------------------------------------------------
    detection = (X_arr > 0).mean(axis=0)           # shape (n_genes,)

    # clamp alpha / gamma to sensible intervals
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma if gamma > 0 else 1.0)

    # basic detection‑driven weight
    weight_gene = alpha * np.power(detection, gamma)   # ∈[0, α]

    if gene_expr_weight:
        # median expression (adds robustness for very sparse genes)
        median_expr = np.median(X_arr, axis=0)
        # scale factor that gives a smooth transition between 0 and 1
        # use the 50‑th percentile of non‑zero medians as a reference
        pos_medians = median_expr[median_expr > 0]
        if pos_medians.size == 0:
            expr_factor = np.ones_like(median_expr)
        else:
            ref = np.percentile(pos_medians, 50)   # typical non‑zero median
            expr_factor = median_expr / (median_expr + ref + 1e-12)
        weight_gene *= expr_factor

    # clip once more to stay inside [0, 1]
    weight_gene = np.clip(weight_gene, 0.0, 1.0)

    # ------------------------------------------------------------------
    # 9️⃣ Blend raw and diffused sqrt‑values gene‑wise
    # ------------------------------------------------------------------
    # broadcasting weight_gene (shape (genes,)) across cells
    blended_sqrt = (1.0 - weight_gene) * X_sqrt + weight_gene * diffused_sqrt

    # ------------------------------------------------------------------
    # 🔟 Library‑size normalisation (rows → sum = 1) – keep sqrt‑library size
    # ------------------------------------------------------------------
    blended_norm, libsize = scprep.normalize.library_size_normalize(
        blended_sqrt, rescale=1.0, return_library_size=True
    )   # libsize = sum(blended_sqrt, axis=1)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Inverse sqrt‑transform + restore original library size
    # ------------------------------------------------------------------
    denoised = np.square(blended_norm) * libsize[:, None]
    np.maximum(denoised, 0, out=denoised)   # safety net for negative round‑off

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Optional shrinkage of tiny positive values (crucial for Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] Applying shrinkage (beta = {:.3g})".format(beta_shrink))
        denoised = _shrink_small_values(denoised, beta_shrink)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Return dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return denoised
